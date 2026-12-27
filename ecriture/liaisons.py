"""Le réseau qui lie les lettres : python -m ecriture.liaisons <numéro du groupe> [examen | reprise]

Avec `examen`, refait passer l'examen au dernier réseau appris, sans le réentraîner. Avec `reprise`, continue de l'entraîner.

Il reçoit l'endroit et la direction où une lettre finit, la lettre suivante, et la hauteur et la direction où elle commence.
Il trace le chemin entre les deux, sans lever le stylo, et décide ainsi de l'écart entre les lettres.
Il apprend sur de vrais mots attachés (`brush.py`). Les lettres elles-mêmes restent celles des autres réseaux.
"""
import json
import multiprocessing
import os
import pickle
import string
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np

from ecriture import brush
from ecriture.groupes import DOSSIER, PERSONNE, SEUIL, SOIN, Entraineur, preparer
from ecriture.reseau import RHO_MAX, SIGMA_MIN, Stylo, entree, softmax
from ecriture.signes import decomposer
from ecriture.traits import FIN, TRACE, en_sequence, en_traits

# (lettres qui finissent, lettres qui suivent), du plus simple au plus dur
# Chaque groupe contient les précédents : il part de leur réseau et les révise.
GROUPES = (("acdegluy", "elf"), ("acdegluynm", "elfnmruvwyp"), ("acdegluynmfrvw", "elfnmruvwyp"),
           ("acdegluynmfrvw", "elfnmruvwypacdgoqs"),
           ("acdegluynmfrvwhitxz", "elfnmruvwypacdgoqshbktijxz"))
MOTS = {1: ["elle", "celle", "gel"], 2: ["lune", "une", "menu"], 3: ["verre", "rêve", "neuf"], 4: ["canal", "madame", "nuage"],
        5: ["minuit", "huit", "lettre"]}
BOUCLES = "elf"     # on entre dans ces lettres en montant ; les autres commencent en haut, par une pointe
HAUTES = "rvw"      # ces lettres finissent en haut : la main redescend dans un petit creux avant la suivante
CREUX = 0.3         # hauteur habituelle de ce creux
CREUX_POINTE = 0.62  # avant une pointe, un creux profond ferait une jambe de trop : le n se lirait m
REMONTEE = {"e": 0.08, "l": 0.08, "f": 0.08, "p": 0.35}  # du creux à la lettre suivante, au moins ça ; 0.25 pour les autres
JOURNAL = DOSSIER / "essais" / "entrainement.json"  # l'entraînement en cours, pour la page
RONDES = "acdgoqs"  # la main monte jusqu'en haut à droite, puis repart en arrière
GRANDES = "hbkt"    # la main monte jusqu'en haut de la lettre, puis redescend
ETIRE = 1.0, 1.5    # nos grandes lettres sont plus hautes que celles des vraies personnes : on étire leurs gestes
EPAULE = 0.2        # où l'on aborde le c : à cette distance de son dos
ECART_C = 0.25, 0.33  # espace avant ce dos, si la main vient du bas ou du haut ; l'avance mesurée chez les vraies personnes va, elle, jusqu'au crochet
PAS = 0.06          # distance entre deux points d'une liaison, en hauteur de « x »
POINTS_MAX = 55
HAUT_GRANDES = 2.4
HAUT = 0.9, 1.3     # au-dessus, ce n'est plus la liaison mais la lettre suivante (boucles, pointes)
MONTEE = 0.12       # une liaison monte au moins de ça
MONTEE_HAUTE = 0.24 # vers le l et le f, assez hauts pour qu'on y entre plus loin ; le e y perdrait sa boucle
SORTIE = (0.02, 0.08)  # hauteurs où une lettre peut s'arrêter pour être liée
VIRAGE = 0.15       # hauteur où une lettre qui descend raide passe la main à la liaison
ENTREE = 25         # pente, en degrés, à partir de laquelle on entre dans la lettre suivante
ATTACHEES = 600     # vraies lettres attachées montrées au lecteur, par lettre, au plus
TOURS, LOTS, LOT = 24, 100, 64
AERE = 0.65         # on vise un écart un peu généreux : 65 % des vraies liaisons sont plus serrées
SERRE = {"haut pointe": 0.45}  # sauf ici : trop de place avant un n ajoute une jambe, et il se lit m
PLUS_PRES = {"fn": 0.7}  # même raison, mais les autres lettres vers le n restent larges : la boucle du e le toucherait
VARIE = 0.3         # part de la variété des écarts humains que l'on garde
ESSAIS = 12         # le contrôleur fait refaire une liaison au plus autant de fois


def genre(a, b):
    """Les mesures de la lettre `b` changent si la main arrive du haut. Ces liaisons sont rares : on les mesure par famille."""
    return b if a not in HAUTES else "haut e" if b == "e" else "haut boucle" if b in BOUCLES else "haut ronde" if b in RONDES else "haut grande" if b in GRANDES else "haut pointe"


def mesure(plans, nom, a, b):
    return plans[nom].get(genre(a, b), plans[nom][b])


def noter(**champs):
    """Écrit où en est l'entraînement. La page le relit ; une écriture manquée n'arrête rien."""
    try:
        journal = json.loads(JOURNAL.read_text("utf-8")) if "numero" not in champs else {}
        partiel = JOURNAL.with_suffix(".partiel")
        partiel.write_text(json.dumps({**journal, **champs, "heure": time.time()}, ensure_ascii=False), "utf-8")
        partiel.replace(JOURNAL)
    except (OSError, ValueError):
        pass


def direction(d):
    return d / (np.hypot(*d) + 1e-9)


def angle(a, b):
    """Angle entre deux directions, en degrés."""
    return float(np.degrees(np.arccos(np.clip(np.dot(direction(a), direction(b)), -1, 1))))


def regulier(t):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(t, axis=0).T))]
    s = np.arange(0, d[-1], PAS)
    return np.stack([np.interp(s, d, t[:, k]) for k in (0, 1)], 1)


def extraire(dessins, avant, apres):
    """Les vraies liaisons : [(première lettre, suivante, personne, chemin, indice du creux, bord gauche de la suivante, frontière,
    bord droit de la première)].

    La frontière est le nombre de points entre le creux et l'endroit où les vraies personnes changent de lettre.

    Le chemin va d'un peu avant le creux entre les deux lettres jusqu'au bout de la montée vers la seconde.
    """
    liaisons = []
    for texte, qui, xy, leve, lettre in dessins:
        for j in np.flatnonzero((lettre[1:] == lettre[:-1] + 1) & (lettre[:-1] >= 0) & ~leve[:-1]):
            a, b = texte[lettre[j]], texte[lettre[j + 1]]
            if a not in avant or b not in apres:
                continue
            i, k = j, j + 1
            while i > 0 and lettre[i - 1] == lettre[j] and not leve[i - 1]:
                i -= 1
            while k < len(xy) - 1 and lettre[k + 1] == lettre[j + 1] and not leve[k]:
                k += 1
            if j - i < 2 or k - j < 3:
                continue
            gauche, droite = regulier(xy[i:j + 1]), regulier(xy[j:k + 1])
            if len(gauche) < 3 or len(droite) < 3:
                continue
            chemin, n = np.vstack([gauche, droite[1:]]), len(gauche) - 1
            if a in HAUTES:
                sommet, creux = creux_haut(chemin, n)
                if sommet is None:
                    continue
            else:
                de, a_ = max(0, n - 10), min(len(chemin), n + 8)
                sommet, creux = None, de + int(chemin[de:a_, 1].argmin())
            fin = creux
            while fin + 1 < len(chemin) and chemin[fin, 1] < (HAUT_GRANDES if b in GRANDES else HAUT[b not in BOUCLES]) and chemin[fin + 1, 1] > chemin[creux:fin + 1, 1].max() - 0.05:
                fin += 1
            fin = creux + int(chemin[creux:fin + 1, 1].argmax())
            debut = max(0, creux - 7 if sommet is None else sommet - 2)
            monte, bas = (0.3, 0.5) if sommet is None else (0.15, 0.85)
            if chemin[fin, 1] - chemin[creux, 1] > monte and chemin[creux, 1] < bas and fin - debut < 38:
                liaisons.append((a, b, qui, chemin[debut:fin + 1], creux - debut, chemin[fin:, 0].min(), n - creux,
                                 chemin[:(creux if sommet is None else sommet) + 1, 0].max()))
    return liaisons


def creux_haut(chemin, n):
    """(sommet où finit un r, un v ou un w, creux qui suit), autour du changement de lettre `n` ; (None, None) sinon."""
    y, creux = chemin[:, 1], n
    while creux + 1 < len(y) and y[creux + 1] < y[creux]:
        creux += 1
    while creux > 0 and y[creux - 1] < y[creux]:
        creux -= 1
    sommet = creux
    while sommet > 0 and y[sommet - 1] >= y[sommet]:
        sommet -= 1
    # Sinon ce creux est le bas du v lui-même : la lettre n'était pas encore remontée.
    bon = sommet > 0.45 * n and y[:sommet + 1].min() < y[sommet] - 0.3 and y[sommet] > 0.5
    return (sommet, creux) if bon else (None, None)


def part_haute(liaison):
    """La part du chemin, depuis le sommet, qui appartient encore à la première lettre."""
    chemin, creux, frontiere = liaison[3], liaison[4], liaison[6]
    return min(1, max(0, creux + frontiere - 2) / max(1, len(chemin) - 3))  # le chemin commence deux points avant le sommet


def couper(liaison, r, hauteurs):
    """Une demande et sa réponse : un départ près du creux, une arrivée à la hauteur où commence la lettre suivante."""
    a, b, _, chemin, creux, bord, _, droite = liaison
    if b in GRANDES:
        chemin = chemin * [1, r.uniform(*ETIRE)]
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(chemin, axis=0).T))]
        chemin, creux = regulier(chemin), int(round(d[creux] / PAS))
        if a in HAUTES and creux < 3 or len(chemin) > POINTS_MAX - 2 or creux > len(chemin) - 3:
            return None
    but = r.normal(*hauteurs[("haut " if a in HAUTES else "") + b])
    fin = creux + int(np.abs(chemin[creux:, 1] - but).argmin())
    if a in HAUTES:  # le creux est parfois aussi haut que le but : on attend que la main remonte vraiment
        while fin < len(chemin) - 1 and angle(chemin[fin] - chemin[fin - 1], [1, 0]) < ENTREE or chemin[fin, 1] <= chemin[creux, 1]:
            fin += 1
            if fin >= len(chemin) - (b in BOUCLES):
                return None
    possibles = [i for i in range(1, min(5, fin - 2)) if i <= max(2, creux - 1)] if a in HAUTES else [i for i in range(1, fin - 1) if chemin[fin, 1] - chemin[i, 1] >= MONTEE and (i <= creux or chemin[i, 1] < 0.45)]
    if not possibles:
        return None
    i = possibles[r.integers(len(possibles))]
    return demande(a, b, chemin[i, 1], chemin[i] - chemin[max(0, i - 2)], chemin[fin, 1],
                   chemin[min(fin + (b in BOUCLES), len(chemin) - 1)] - chemin[fin - 2 + (b in BOUCLES)],
                   max(0, chemin[fin, 0] - bord), chemin[fin, 0] - chemin[i, 0],
                   max(0, droite - chemin[i, 0]), chemin[i:fin + 1, 1].min() if a in HAUTES else None), chemin[i:fin + 1] - [chemin[i, 0], 0]


def demande(a, b, y0, d0, y1, d1, place, vise, depasse=0, creux=None):
    """`place` : de combien la seconde lettre déborde à gauche de son point d'entrée (la boucle du e).

    `vise` : de combien avancer pour arriver au début de la seconde lettre. `depasse` : de combien la première déborde à
    droite de son point de sortie. Il ne sert qu'à mesurer l'espace entre les deux. `creux` : jusqu'où redescendre, si la main
    part du haut.
    """
    return {"creux": None if creux is None else float(creux), "vise": float(vise), "depasse": float(depasse), "place": float(place), "a": a, "b": b, "y0": float(y0), "d0": direction(d0), "y1": float(y1), "d1": direction(d1)}


def percevoir(demandes, mouvement, pos):
    """L'entrée du réseau ; à la place de la progression dans la lettre : ce qui reste à monter,
    la direction d'arrivée, la place à laisser à la lettre suivante, et ce qui reste à avancer."""
    reste = np.array([[q["y1"] - y, *q["d1"]] for q, y in zip(demandes, pos[:, 1])])
    x = entree(mouvement, np.full(len(pos), TRACE), pos, reste)
    x[:, 3] = [q["place"] - v for q, v in zip(demandes, pos[:, 0])]  # à la place du stylo levé,
    x[:, 4] = [q["vise"] - v for q, v in zip(demandes, pos[:, 0])]   # et de la fin, qui ne servent pas ici
    # Le stylo est toujours posé ; quand la main part du haut, cette case dit aussi ce qui reste à descendre.
    x[:, 2] = [1 if q["creux"] is None else 1 + q["creux"] - y for q, y in zip(demandes, pos[:, 1])]
    return x


def assembler(stylo, exemples):
    T, N = max(len(c) for _, c in exemples) - 1, len(exemples)
    x, y = np.zeros((T, N, 10), np.float32), np.zeros((T, N, 2), np.float32)
    etat, masque = np.zeros((T, N), int), np.zeros((T, N), np.float32)
    for n, (q, c) in enumerate(exemples):
        t = len(c) - 1
        y[:t, n] = np.diff(c, axis=0) / PAS
        x[:t, n] = percevoir([q] * t, np.vstack([q["d0"], y[:t - 1, n]]), c[:-1])
        etat[t - 1, n], masque[:t, n] = FIN, 1
    return {"x": x, "y": y, "etat": etat, "masque": masque, **_lettres(stylo, [q for q, _ in exemples])}


def _lettres(stylo, demandes):
    return {"car": np.array([stylo.alphabet.index(q["b"]) for q in demandes]),
            "style": np.array([stylo.alphabet.index(q["a"]) for q in demandes])}


def tracer(stylo, demandes, soin=SOIN, graine=None, controle=True):
    """Les chemins demandés, départ (0, y0) compris. Avec `controle`, une liaison qui rate son arrivée est refaite."""
    r = np.random.default_rng(graine)
    meilleurs, notes = [None] * len(demandes), np.full(len(demandes), np.inf)
    for _ in range(ESSAIS if controle else 1):
        a_faire = np.flatnonzero(notes > 1)
        if not len(a_faire):
            break
        for i, c in zip(a_faire, _tracer(stylo, [demandes[i] for i in a_faire], soin, r)):
            note = ecart(stylo, demandes[i], c)
            if note < notes[i] or meilleurs[i] is None:
                meilleurs[i], notes[i] = c, note
    return meilleurs


def ecart(stylo, q, c):
    """1 ou moins : la liaison arrive à l'endroit visé, dans la bonne direction."""
    return max(abs(c[-1, 1] - q["y1"]) / 0.08, abs(c[-1, 0] - q["vise"]) / 0.12,
               angle(c[-1] - c[max(0, len(c) - 3)], q["d1"]) / stylo.plans["angle"],
               0 if q["creux"] is None else abs(c[:, 1].min() - q["creux"]) / 0.15)


def _tracer(stylo, demandes, soin, r):
    p, N, temperature = stylo.p, len(demandes), 1 - 0.95 * soin
    lettres = _lettres(stylo, demandes)
    fixe = np.hstack([p["C"][lettres["car"]], p["S"][lettres["style"]]])
    h = c = np.zeros((N, p["V"].shape[0]), np.float32)
    pos = np.array([[0, q["y0"]] for q in demandes])
    mouvement, chemins, l = np.array([q["d0"] for q in demandes]), [[x] for x in pos], np.arange(N)
    but, actif = np.array([q["y1"] for q in demandes]), np.ones(N, bool)
    passe = pos[:, 1] <= but  # partie de plus haut que son but, la main doit d'abord redescendre
    for _ in range(POINTS_MAX):
        x = percevoir(demandes, mouvement, pos).astype(np.float32)
        h, c, _ = stylo._pas(np.hstack([x, fixe]), h, c)
        parts, mx, my, ex, ey, tr, s = stylo._decouper(h @ p["V"] + p["bv"])
        k = (softmax(parts / max(temperature, 0.05)).cumsum(1) > r.random((N, 1)) * 0.999999).argmax(1)
        a, b = r.normal(size=(2, N)) * np.sqrt(temperature)
        rho = RHO_MAX * tr[l, k]
        mouvement = np.stack([mx[l, k] + (ex[l, k] + SIGMA_MIN) * a,
                              my[l, k] + (ey[l, k] + SIGMA_MIN) * (rho * a + np.sqrt(1 - rho ** 2) * b)], 1)
        fini = softmax(s / max(temperature, 0.3))[:, FIN] > r.random(N)
        pos = pos + mouvement * PAS
        for i in np.flatnonzero(actif):
            chemins[i].append(pos[i])
        passe |= pos[:, 1] <= but
        actif &= ~(fini | passe & (pos[:, 1] > but + 0.08))
        if not actif.any():
            break
    return [np.array(c) for c in chemins]


def entrer(b, trait, y0):
    """La lettre suivante, prise là où elle monte déjà, comme dans les vrais mots attachés, ou à sa pointe du haut.

    Le e isolé commence par une barre horizontale : dans un mot, c'est la liaison qui la remplace.
    """
    if b == "c":  # on l'aborde par le dos, puis on repasse sur l'arrondi jusqu'au crochet : la liaison ne ferme pas son ouverture
        n = 0
        while n + 4 < len(trait) and trait[n, 0] - trait[:, 0].min() > EPAULE:
            n += 1
        return np.vstack([trait[n:0:-1], trait])
    if b in RONDES:
        return trait  # le rond doit se refermer sur son point de départ
    if b not in BOUCLES:
        return trait[int(trait[:4, 1].argmax()):]
    n, monte = 0, lambda k: angle(trait[k + 1] - trait[k], [1, 0]) >= ENTREE and trait[k + 1, 1] > trait[k, 1]
    while n < 6 and n + 4 < len(trait) and not monte(n):
        n += 1
    while n + 3 < len(trait) and trait[n, 1] < y0 + (MONTEE if b == "e" else MONTEE_HAUTE) and trait[n + 1, 1] > trait[n, 1]:
        n += 1
    return trait[n:]


def sortir(trait):
    """La première lettre, sans le bout de sa queue s'il remonte trop haut ou descend trop bas.

    Trop haut, il ne resterait plus de place pour la boucle du e. Trop bas, la liaison ferait un détour ; et si la
    lettre descend raide, il faut commencer à tourner avant d'arriver sur la ligne.
    """
    n = len(trait)
    while n > 4:
        dx, dy = trait[n - 1] - trait[n - 2]
        bas = VIRAGE if -dy > abs(dx) else SORTIE[0]
        if not (dy > 0 and trait[n - 1, 1] > SORTIE[1] or dy < 0 and trait[n - 1, 1] < bas):
            break
        n -= 1
    return trait[:n]


def possible(vise, monte, d0, d1):
    """Borne l'avance à ce que permettent les directions de départ et d'arrivée.

    La pente moyenne d'une courbe simple reste entre ses deux pentes. Une main qui descend encore, ou qui longe la ligne,
    peut avancer autant qu'elle veut avant de remonter : seule la borne basse compte.
    """
    pentes = [np.degrees(np.arctan2(d[1], max(d[0], 1e-3))) for d in (d0, d1)]
    longueur = lambda degres: monte / np.tan(np.radians(degres))
    vise = max(vise, longueur(min(max(pentes) + 10, 85)))
    return min(vise, longueur(max(min(pentes) - 10, 10))) if pentes[0] > 25 else vise


def demander(plans, a, trait_a, b, trait_b, r=None):
    """(la demande pour lier la fin du premier trait au début du second, les deux traits raccourcis).

    La cible suit les vraies personnes : leur avance habituelle, ou plus s'il le faut pour garder leur espace entre les
    lettres (la boucle du e déborde des deux côtés). Elle varie un peu avec `r`.
    """
    haut = a in HAUTES
    trait_a = trait_a if haut else sortir(trait_a)
    trait_b = entrer(b, trait_b, CREUX if haut else trait_a[-1, 1])
    arrivee = trait_b[1] - trait_b[0] if b in BOUCLES or b == "c" else mesure(plans, "arrivee", a, b)  # avant une pointe, la main monte encore
    avance, espace, dispersion = (v * PLUS_PRES.get(a + b, 1) for v in mesure(plans, "ecart", a, b))
    if b == "c":
        avance, espace = 0, ECART_C[haut]
    place, depasse = trait_b[0, 0] - trait_b[:, 0].min(), trait_a[:, 0].max() - trait_a[-1, 0]
    creux = len(trait_a) - 1
    while creux > 0 and trait_a[creux - 1, 1] < trait_a[creux, 1]:
        creux -= 1
    vise = place + depasse + espace
    if not haut and trait_a[creux, 1] > -0.3:  # sinon la main remonte de la boucle du g ou du y : elle n'a pas de creux à tourner
        vise = max(vise, avance - (trait_a[-1, 0] - trait_a[creux, 0]))
    vise += 0 if r is None else VARIE * dispersion * float(np.clip(r.normal(), -1.5, 1.5))
    if not haut:
        vise = possible(vise, trait_b[0, 1] - trait_a[-1, 1], trait_a[-1] - trait_a[-2], arrivee)
    return demande(a, b, trait_a[-1, 1], trait_a[-1] - trait_a[-2], trait_b[0, 1], arrivee, place, vise, depasse,
                   min(plans["creux"][genre(a, b)], trait_b[0, 1] - REMONTEE.get(b, 0.25)) if haut else None), trait_a, trait_b


def ajuster(chemin, y1):
    """Rattrape le petit écart de hauteur qui reste, réparti sur tout le chemin : les lettres restent sur la ligne."""
    return chemin + np.c_[np.zeros(len(chemin)), np.linspace(0, y1 - chemin[-1, 1], len(chemin))]


def lier(stylo, lettres, soin=SOIN, graine=None, part=1.0):
    """Attache les lettres d'un mot. `lettres` : [(caractère de base, ses traits)], chacune dans son propre repère.

    Renvoie les groupes de lettres liées, chacun étant une liste de traits. Le corps d'une lettre est son premier trait.
    """
    return [[g["corps"], *g["reste"]] for g in attacher(stylo, lettres, soin, graine, part=part)]  # les accents, une fois le mot écrit


def attacher(stylo, lettres, soin=SOIN, graine=None, controle=True, part=1.0):
    """Comme `lier`, avec en plus les `liens` de chaque groupe : (premier point, dernier point) dans son corps.

    `part` : la part des paires qui s'attachent, tirée au hasard (1 = toutes celles que le réseau sait lier).
    """
    paires = stylo.plans["paires"]
    corps, demandes, r = [t[0] for _, t in lettres], [], np.random.default_rng(graine)
    liees = [a + b in paires and len(ta[0]) > 2 and len(tb[0]) > 3 and (part >= 1 or r.random() < part)
             for (a, ta), (b, tb) in zip(lettres[:-1], lettres[1:])]
    for i in np.flatnonzero(liees):
        q, corps[i], corps[i + 1] = demander(stylo.plans, lettres[i][0], corps[i], lettres[i + 1][0], corps[i + 1], r)
        demandes.append(q)
    chemins, groupes = iter(tracer(stylo, demandes, soin, graine, controle)), []
    for i, (_, traits) in enumerate(lettres):
        if i and liees[i - 1]:
            chemin = ajuster(next(chemins), corps[i][0, 1])
            courant = groupes[-1]["corps"]
            place = [courant[-1, 0] + chemin[-1, 0] - corps[i][0, 0], 0]
            groupes[-1]["liens"].append((len(courant) - 1, len(courant) + len(chemin) - 2))
            groupes[-1]["corps"] = np.vstack([courant, chemin[1:] + [courant[-1, 0], 0], corps[i][1:] + place])
            groupes[-1]["reste"] += [t + place for t in traits[1:]]
        else:
            groupes.append({"corps": corps[i], "reste": list(traits[1:]), "liens": []})
    return groupes


# --- apprentissage et examen -------------------------------------------------------------------------
def examiner(stylo, plume, juges, paires, fois, graine, controle=True):
    """Lie de vraies sorties du réseau des lettres. Notes par paire : première lettre lue, seconde lue, liaison bien raccordée."""
    paires = [p for p in paires for _ in range(fois)]
    entieres = [en_traits(*d) for d in plume.tracer("".join(paires), PERSONNE, SOIN, graine, True)]
    traits, restes = [t[0] for t in entieres], [t[1:] for t in entieres]  # les points et les barres se posent à la fin
    demandes, r = [], np.random.default_rng(graine)
    for i in range(len(paires)):
        q, traits[2 * i], traits[2 * i + 1] = demander(stylo.plans, paires[i][0], traits[2 * i], paires[i][1], traits[2 * i + 1], r)
        demandes.append(q)
    chemins = tracer(stylo, demandes, SOIN, graine, controle)
    bien = [ecart(stylo, q, c) <= 1 for q, c in zip(demandes, chemins)]
    seules, attendu = [], ""
    for i, (paire, q, c) in enumerate(zip(paires, demandes, chemins)):
        c = ajuster(c, q["y1"])
        m = mesure(stylo.plans, "coupe", *paire)  # là où les vraies personnes changent de lettre
        m = round(m * (len(c) - 1)) if paire[0] in HAUTES else int(c[:, 1].argmin()) + m
        m = min(max(1, m), len(c) - 2)
        a, b = traits[2 * i], traits[2 * i + 1]
        seules += [en_sequence([np.vstack([a, c[1:m + 1] + [a[-1, 0], 0]]), *restes[2 * i]]),
                   en_sequence([np.vstack([c[m:-1] - [c[-1, 0] - b[0, 0], 0], b]), *restes[2 * i + 1]])]
        attendu += paire
    lues, qui = lire_avec(juges, attendu, seules), np.array(paires)
    return {p: (float(lues[::2][qui == p].mean()), float(lues[1::2][qui == p].mean()), float(np.mean(np.array(bien)[qui == p])))
            for p in dict.fromkeys(paires)}


def mesurer_departs(plume, lettres, fois=100, y0=0.1):
    """Hauteur où chaque lettre commence dans l'écriture du réseau : (milieu, dispersion)."""
    d = plume.tracer("".join(c * fois for c in lettres), PERSONNE, SOIN, 3, True)
    y = np.array([entrer(c, en_traits(*x)[0], y0)[0, 1] for c, x in zip(np.repeat(list(lettres), fois), d)]).reshape(len(lettres), fois)
    return {c: (float(np.median(v)), max(0.1, float(v.std()) * 1.5)) for c, v in zip(lettres, y)}


def mesurer_ampleur(plume, redresses, lettres="aenu"):
    """De combien l'écriture du réseau est plus large que celle des vraies personnes : les espaces doivent suivre."""
    d = plume.tracer("".join(c * 60 for c in lettres), PERSONNE, SOIN, 3, True)
    notres = np.median([np.ptp(p[:, 0]) for p, _ in d])
    vraies = [np.ptp(xy[l == k, 0]) for t, _, xy, _, l in redresses for k, c in enumerate(t) if c in lettres and (l == k).sum() > 5]
    return float(notres / np.median(vraies))


def mesurer_ecarts(reelles, apres, ampleur=1.0):
    """Chez les vraies personnes, pour chaque lettre suivante : (avance depuis le creux, espace de bord à bord, variété)."""
    mesures, aere = {genre(q["a"], q["b"]): ([], []) for q, _ in reelles}, lambda v, g: np.quantile(v, SERRE.get(g, AERE))
    for q, c in reelles:
        creux, m = int(c[:, 1].argmin()), mesures[genre(q["a"], q["b"])]
        if creux:  # un chemin coupé après le creux paraîtrait trop court
            m[0].append(c[-1, 0] - c[creux, 0])
        m[1].append(c[-1, 0] - q["place"] - q["depasse"])
    return {b: [float(ampleur * f(v)) for f, v in ((lambda v: aere(v, b), avances), (lambda v: aere(v, b), espaces), (np.std, avances))]
            for b, (avances, espaces) in mesures.items()}


def apprendre(numero, reprise=False, graine=0):
    """`reprise` : continue le dernier essai, en apprentissage fin."""
    from ecriture import dedans
    from ecriture.serveur import dernier_groupe
    avant, apres = GROUPES[numero - 1]
    debut = time.time()
    redresses = brush.redresser(brush.lire())
    liaisons = extraire(redresses, avant, apres)
    examen = [x for x in liaisons if x[2] % 6 == 0]  # personnes jamais montrées au réseau
    vraies = [x for x in liaisons if x[2] % 6]
    print(f"{len(vraies)} vraies liaisons pour apprendre, {len(examen)} d'autres personnes pour vérifier, {time.time() - debut:.0f} s", flush=True)
    plume = dernier_groupe()[1]
    hauteurs = mesurer_departs(plume, apres)
    hauteurs |= {"haut " + b: v for b, v in mesurer_departs(plume, apres, y0=CREUX).items()}
    r = np.random.default_rng(graine)
    par_paire = {}
    for x in vraies:
        par_paire.setdefault(x[0] + x[1], []).append(x)
    print("Exemples :", " ".join(f"{p} {len(v)}" for p, v in sorted(par_paire.items())), flush=True)
    noms = sorted(par_paire)
    parts = np.array([len(par_paire[p]) ** 0.5 for p in noms])  # les paires rares reviennent plus souvent

    def tirer(n, source=None):
        lot = []
        while len(lot) < n:
            v = source or par_paire[noms[r.choice(len(noms), p=parts / parts.sum())]]
            e = couper(v[r.integers(len(v))], r, hauteurs)
            if e:
                lot.append(e)
        return lot

    essai = DOSSIER / "essais" / f"liaisons_{numero}.npz"
    stylo = Stylo.charger(essai if reprise else DOSSIER / f"liaisons_{numero - 1}.npz") if numero > 1 or reprise else Stylo(string.ascii_lowercase, graine)
    reelles = tirer(1000 * len(apres))
    tournants = [angle(c[-1] - c[max(0, len(c) - 3)], q["d1"]) for q, c in reelles if q["b"] in BOUCLES]
    genres = sorted({genre(x[0], x[1]) for x in vraies})
    arrivees = {g: np.median([q["d1"] for q, _ in reelles if genre(q["a"], q["b"]) == g], 0) for g in genres}
    stylo.plans = {"paires": [a + b for a in avant for b in apres],
                   "ecart": mesurer_ecarts(reelles, apres, mesurer_ampleur(plume, redresses)),
                   "arrivee": {b: direction(v).tolist() for b, v in arrivees.items()},
                   "coupe": {g: (float if "haut" in g else int)(np.median([part_haute(x) if "haut" in g else x[6] for x in vraies if genre(x[0], x[1]) == g])) for g in genres},
                   "creux": {g: float(np.quantile([q["creux"] for q, _ in reelles if genre(q["a"], q["b"]) == g], AERE)) for g in genres if "haut" in g} | {"haut pointe": CREUX_POINTE, "haut grande": CREUX_POINTE},
                   "angle": max(20.0, float(np.quantile(tournants, 0.98)))}
    print({k: v for k, v in stylo.plans.items() if k != "paires"}, flush=True)
    controle = assembler(stylo, tirer(600, examen))
    e = Entraineur(stylo, graine)
    fois = max(12, min(30, 7500 // len(stylo.plans["paires"])))  # essais par paire, pour suivre les progrès
    essais = [p for p in stylo.plans["paires"] for _ in range(fois)]
    dessins = [en_traits(*d)[0] for d in plume.tracer("".join(essais), PERSONNE, SOIN, 5, True)]
    demandes = [demander(stylo.plans, p[0], dessins[2 * i], p[1], dessins[2 * i + 1], r)[0] for i, p in enumerate(essais)]
    base = parts.copy()
    (DOSSIER / "essais").mkdir(exist_ok=True)
    suivie = dedans.choisir_exemple(vraies, MOTS[numero][0], hauteurs)
    precedents = {k: v.copy() for k, v in e.stylo.p.items()}
    histoire, modeles = [], [(m, ecrire_mot(plume, m)) for m in MOTS[numero]]

    def montrer(tour, **mesures):
        """Les mêmes lettres à chaque tour, sans contrôleur : seules les liaisons changent."""
        mots = [[{"corps": g["corps"].round(3).tolist(), "reste": [t.round(3).tolist() for t in g["reste"]], "liens": g["liens"]}
                 for g in attacher(e.lisse, lettres, graine=1, controle=False)] for _, lettres in modeles]
        geste, = tracer(e.lisse, [suivie[0]], SOIN, 1, False)
        histoire.append({"tour": tour, "secondes": round(time.time() - debut), "mots": mots, **mesures,
                         "activite": dedans.simple(dedans.activite(e.lisse, suivie[0], geste), 3),
                         "influence": dedans.simple(dedans.influence(e.stylo, controle), 3),
                         "change": dedans.changement(precedents, e.stylo.p), "parties": dedans.garder_poids(e.stylo, tour)})
        precedents.update({k: v.copy() for k, v in e.stylo.p.items()})
        noter(numero=numero, tours=TOURS, phase="apprentissage", noms=MOTS[numero], avant=avant, apres=apres,
              liaisons=len(vraies), histoire=histoire)

    def noter_paires(tour):
        bien = np.array([ecart(e.lisse, q, c) <= 1 for q, c in zip(demandes, tracer(e.lisse, demandes, SOIN, tour, False))])
        return dict(zip(stylo.plans["paires"], bien.reshape(-1, fois).mean(1).tolist()))

    montrer(0, paires=noter_paires(0))
    for tour in range(1, TOURS + 1):
        pas = 0.002 if tour <= TOURS // 2 and not reprise else 0.0006
        perte = sum(e.corriger(assembler(stylo, tirer(LOT)), pas) for _ in range(LOTS - 1))
        derniere, ralenti = dedans.pas_au_ralenti(e, [suivie, *tirer(LOT - 1)], pas)  # le dernier pas du tour, montré dans la page
        perte, ralenti = (perte + derniere) / LOTS, dedans.simple(ralenti)
        if tour % 3 == 0:
            ailleurs = sum(e.lisse.perte(controle, gradients=False)[:2])
            # Correction : une liaison que le réseau rate sans contrôleur revient plus souvent.
            bien = noter_paires(tour)
            parts = base * [1 + 6 * (1 - bien[p]) for p in noms]
            print("         seul, raccords :", f"{np.mean(list(bien.values())):.1%}, les pires",
                  " ".join(f"{p} {v:.0%}" for p, v in sorted(bien.items(), key=lambda x: x[1])[:6]))
            print(f"tour {tour:2d}  erreur {perte:6.3f}  personnes jamais vues {ailleurs:6.3f}  {time.time() - debut:.0f} s", flush=True)
            montrer(tour, erreur=perte, pas=ralenti, paires=bien)
        else:
            montrer(tour, erreur=perte, pas=ralenti)
    noter(phase="examen")
    e.lisse.sauver(DOSSIER / "essais" / f"liaisons_{numero}.npz")
    return valider(numero)


def ecrire_mot(plume, mot):
    """Les lettres d'un mot, sans leurs accents, prêtes à être liées."""
    mot = "".join(decomposer(c)[0] for c in mot)
    return [(c, en_traits(*d)) for c, d in zip(mot, plume.tracer(mot, PERSONNE, SOIN, 1, True))]


def lire_avec(juges, attendu, dessins):
    """Quelles lettres sont reconnues par au moins un des deux juges ?"""
    lues = np.array([x == y for x, y in zip(attendu, juges[0].lire(dessins))])
    refusees = np.flatnonzero(~lues)
    if len(refusees):
        lues[refusees] = [attendu[i] == y for i, y in zip(refusees, juges[1].lire([dessins[i] for i in refusees]))]
    return lues


def former_juges():
    """(les deux juges, la part des vraies lettres attachées qu'ils reconnaissent).

    Le lecteur étudie aussi de vraies lettres attachées, sinon il refuse une bonne lettre à cause de son trait d'entrée :
    un n attaché ressemble alors à un m. Une personne sur six est mise de côté : elle sert à mesurer ce que ces mêmes juges
    lisent chez des humains. Former les juges est long : ils sont gardés dans `brush/`.
    """
    garde = brush.DOSSIER / f"juges_{ATTACHEES}.pkl"
    if not garde.exists():
        redresses = brush.redresser(brush.lire())
        a_part = lambda x: x[1] % 6 == 0
        juges = preparer(6, brush.lettres_attachees([x for x in redresses if not a_part(x)], string.ascii_lowercase, ATTACHEES))[1]
        temoins = brush.lettres_attachees([x for x in redresses if a_part(x)], string.ascii_lowercase, 400)
        attendu = "".join(e[0] for e in temoins)
        lues = lire_avec(juges, attendu, [e[3:5] for e in temoins])
        humains = {c: float(np.mean([v for x, v in zip(attendu, lues) if x == c])) for c in sorted(set(attendu))}
        partiel = garde.with_suffix(".partiel")
        partiel.write_bytes(pickle.dumps((juges, humains)))
        partiel.replace(garde)
    return pickle.loads(garde.read_bytes())  # fichier créé ici même, jamais téléchargé


def valider(numero, graine=2036):
    """Fait passer l'examen au dernier réseau appris, et l'enregistre s'il réussit."""
    from ecriture.serveur import dernier_groupe
    stylo, plume = Stylo.charger(DOSSIER / "essais" / f"liaisons_{numero}.npz"), dernier_groupe()[1]
    juges, humains = former_juges()
    barre = {c: min(SEUIL, v) for c, v in humains.items()}  # jamais plus exigeant qu'avec de vraies personnes
    print("Barre sous 95 %, car les juges lisent mal ces lettres même chez des humains :",
          " ".join(f"{c} {v:.0%}" for c, v in barre.items() if v < SEUIL), flush=True)
    paires, notes = stylo.plans["paires"], {}
    with multiprocessing.Pool(3) as pool:  # le réseau seul n'est noté que pour information : moins de tracés
        travaux = {(c, k): pool.apply_async(examiner, (stylo, plume, juges, paires[k::6], 200 if c else 60, graine + k, c))
                   for c in (False, True) for k in range(6)}
        for (c, _), t in travaux.items():
            notes.setdefault(c, {}).update(t.get())
        # 200 tracés laissent une part de hasard : une paire ratée est remesurée sur 2 000 tracés neufs, et cette note décide.
        bon = lambda p, v: v[0] >= barre[p[0]] and v[1] >= barre[p[1]] and v[2] >= SEUIL
        ratees = [p for p, v in notes[True].items() if not bon(p, v)]
        travaux = {p: [pool.apply_async(examiner, (stylo, plume, juges, [p], 500, graine + 100 + k, True)) for k in range(4)]
                   for p in ratees}
        for p, parts in travaux.items():
            avant, notes[True][p] = notes[True][p], tuple(np.mean([t.get()[p] for t in parts], 0).tolist())
            print(f"{p} remesuré sur 2 000 tracés :", " ".join(f"{a:.1%} -> {b:.1%}" for a, b in zip(avant, notes[True][p])), flush=True)
    for nom, n in zip(("réseau seul", "avec contrôleur"), notes.values()):
        for k, quoi in enumerate(("première lettre", "seconde lettre", "raccord")):
            seuil = lambda p: barre[p[k]] if k < 2 else SEUIL
            rates = " ".join(f"{p} {v[k]:.1%}" for p, v in sorted(n.items(), key=lambda x: x[1][k]) if v[k] < seuil(p))
            print(f"Examen, {nom}, {quoi} : moyenne {np.mean([v[k] for v in n.values()]):.1%}, sous la barre : {rates or 'aucune'}", flush=True)
    valide = all(bon(p, v) for p, v in n.items())
    if valide:
        stylo.sauver(DOSSIER / f"liaisons_{numero}.npz")
        (DOSSIER / f"liaisons_{numero}.json").write_text(json.dumps({"barre": barre, "examen": n}), "utf-8")
    noter(phase="fini", valide=valide, examen=n)
    print(f"Groupe {numero}", "validé par les juges." if valide else "non validé.", flush=True)
    return valide


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in map(str, range(1, len(GROUPES) + 1)) or a[1:] not in ([], ["examen"], ["reprise"]):
        sys.exit(__doc__)
    sys.exit(0 if (valider(int(a[0])) if a[1:] == ["examen"] else apprendre(int(a[0]), bool(a[1:]))) else 1)

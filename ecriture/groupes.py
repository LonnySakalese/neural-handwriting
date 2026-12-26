"""Apprend à écrire groupe par groupe : python -m ecriture.groupes <numéro du groupe> [<tour> [<lettres>]]

Le groupe 7 contient toutes les majuscules, le groupe 8 les chiffres, le groupe 9 la ponctuation et les accents.
Chacun a son propre réseau, qui part de ce que savent les lettres : elles ne sont ni révisées, ni modifiées. `python -m ecriture.groupes 7 --departs 3` lance trois entraînements
en même temps, avec des hasards différents, et garde le premier validé.

Avec un tour, reprend l'essai précédent à ce tour, en apprentissage fin. Avec des lettres en plus, reprend l'essai précédent à ce tour, travaille d'abord ces lettres seules,
puis les assemble avec toutes les autres. Exemple : python -m ecriture.groupes 2 10 f

`python -m ecriture.groupes 7 --affiner 5` reprend le réseau validé du groupe 7 et l'affine pour qu'il écrive
seul, sans contrôleur : les instants où il lève le stylo, le repose ou s'arrête comptent 5 fois plus (1 : témoin,
sans pondération). `--affiner 10 groupe_7_moments_5_tour_34` part plutôt de cet essai. Validé sur la note du réseau seul ; le résultat va dans essais/, jamais à la place du réseau validé.

`python -m ecriture.groupes 8 --auto 5` : même affinage, plus l'auto-entraînement. Tous les 5 tours, le réseau
écrit seul chaque caractère ; on garde ses tracés reconnus par les juges et conformes aux indications de forme
(indications.py), et il s'entraîne aussi dessus. Les exemples d'écriture qui suivent les indications sont préférés.

Un groupe repart du réseau du groupe précédent et révise ses lettres. Il n'est enregistré que si le
deux juges reconnaissent plus de 95 % des tracés de chaque lettre, nouvelles et anciennes.
"""
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1" if "--departs" in sys.argv else "2")  # avant NumPy : plus de fils ralentit
import numpy as np

from ecriture.direct import Direct, Muet
from ecriture.indications import INDICATIONS, respecte
from ecriture.lecteur import AUTRE, JUMELLES, JugeGeste, Lecteur, reconnu
from ecriture.plan import ACCROCHE, planifier
from ecriture.reseau import Stylo, assembler
from ecriture.signes import CHIFFRES, PONCTUATION
from ecriture.traits import FACONS, MAX_POINTS, charger, en_traits

DOSSIER = Path(__file__).with_name("modeles")
ESSAIS = DOSSIER / "essais"  # le réseau à chaque tour, pour étudier ses erreurs ; ne vaut pas validation
GROUPES = ("aiox", "ltefh", "cgsj", "mnvw", "bdpru", "kyzq", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", CHIFFRES, PONCTUATION)
MAJUSCULES = 7      # ce groupe et les suivants ont chacun leur propre réseau
SEUIL = 0.95
PERSONNE = 1        # la seule écriture que l'on garde ; les autres servent d'exemples
SOIN = 0.8
LOT, LOTS_PAR_TOUR, TOURS_MAX = 32, 150, 40
TOURS_SEULES = 2
TOURS_RAPIDES = 12        # ensuite, apprentissage fin
ASSEZ_BON = 0.75
AUTO_TOURS, AUTO_FOIS, AUTO_PART = 5, 300, 0.3  # auto-entraînement : tous les 5 tours, 300 essais par caractère, 30 % des exemples
# Seuls les caractères qui ont une indication de forme s'auto-entraînent : pour les autres, le tri n'apporte rien
# de nouveau, et le réseau dérive vers ce que les juges tolèrent (essai du 25/12 : le 7 s'est élargi jusqu'à 3 fois).          # le test avec contrôleur est long : inutile tant que le réseau seul est loin du but


def deformer(exemple, r):
    """Légère variation de taille et de pente, pour ne pas apprendre par cœur."""
    c, personne, essai, pos, etats = exemple
    (a, b), pente = r.normal(1, 0.04, 2), r.normal(0, 0.04)
    pos = pos @ np.array([[a, 0], [pente, b]])
    return c, personne, essai, pos - [pos[:, 0].min(), 0], etats


def tester(stylo, juges, lettres, fois, graine, controle=False):
    """Le réseau trace chaque lettre `fois` fois, sans exemple et dans le désordre.

    Part de tracés reconnus par au moins un des deux juges.
    """
    texte = "".join(np.random.default_rng(graine).permutation(list(lettres * fois)))
    dessins = stylo.tracer(texte, PERSONNE, SOIN, graine, controle)
    juste = np.array([reconnu(a, b) for a, b in zip(texte, juges[0].lire(dessins))])
    refuses = np.flatnonzero(~juste)
    if len(refuses):
        juste[refuses] = [reconnu(texte[i], b) for i, b in zip(refuses, juges[1].lire([dessins[i] for i in refuses]))]
    return {c: float(np.mean([j for a, j in zip(texte, juste) if a == c])) for c in lettres}


def bornes_de_taille(exemples):
    """Hauteur et largeur permises : entre le 5e et le 95e centile des vraies écritures."""
    h = [np.ptp(x[3][:, 1]) for x in exemples]
    w = [np.ptp(x[3][:, 0]) for x in exemples]
    return np.percentile(h, [5, 95]), np.percentile(w, [5, 95])


def ses_meilleurs(stylo, juges, lettres, fois, graine, bornes):
    """Le réseau écrit seul `fois` fois chaque caractère ; renvoie ses tracés reconnus, conformes aux indications
    et de taille comparable aux vraies écritures (garde-fou contre la dérive), comme exemples d'entraînement."""
    texte = "".join(c * fois for c in lettres)
    dessins = stylo.tracer(texte, PERSONNE, SOIN, graine, controle=False)
    lus = juges[0].lire(dessins), juges[1].lire(dessins)
    gardes = {c: [] for c in lettres}
    for k, (c, (pos, etats)) in enumerate(zip(texte, dessins)):
        (h0, h1), (w0, w1) = bornes[c]
        taille_ok = h0 <= np.ptp(pos[:, 1]) <= h1 and w0 <= np.ptp(pos[:, 0]) <= w1
        if len(pos) < MAX_POINTS and taille_ok and (reconnu(c, lus[0][k]) or reconnu(c, lus[1][k])) and respecte(c, en_traits(pos, etats)):
            gardes[c].append((c, PERSONNE, -1, pos - [pos[:, 0].min(), 0], etats))
    return gardes


class Entraineur:
    def __init__(self, stylo, graine=0, moments=1, avec_virages=False):
        self.stylo, self.r, self.t, self.moments, self.avec_virages = stylo, np.random.default_rng(graine), 0, moments, avec_virages
        self.m, self.v = ({k: np.zeros_like(x) for k, x in stylo.p.items()} for _ in range(2))
        self.lisse = object.__new__(Stylo)  # moyenne glissante des poids : écriture plus stable
        self.lisse.alphabet, self.lisse.p = stylo.alphabet, {k: x.copy() for k, x in stylo.p.items()}
        self.lisse.plans = stylo.plans

    def lot(self, lot, pas):
        return self.corriger(assembler(self.stylo, lot, moments=self.moments, avec_virages=self.avec_virages), pas)

    def corriger(self, donnees, pas):
        self.t += 1
        *pertes, g = self.stylo.perte(donnees, bruit=self.r)
        norme = np.sqrt(sum(float((x ** 2).sum()) for x in g.values()))
        if not np.isfinite(norme):
            raise FloatingPointError("gradient invalide")
        self.gradient = g
        for k, w in self.stylo.p.items():
            x = g[k] * min(1, 1 / (norme + 1e-9))
            self.m[k] = 0.9 * self.m[k] + 0.1 * x
            self.v[k] = 0.999 * self.v[k] + 0.001 * x * x
            corrige = np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8
            w -= (pas / (1 - 0.9 ** self.t) * self.m[k] / corrige).astype(w.dtype)
            self.lisse.p[k] += (1 - min(0.99, self.t / (self.t + 10))) * (w - self.lisse.p[k])
        return sum(pertes)


def preparer(numero, attachees=()):
    """(exemples de chaque lettre, les deux juges). `attachees` : d'autres vraies lettres, pour le lecteur seulement. Long : à ne faire qu'une fois pour plusieurs entraînements."""
    lettres = GROUPES[numero - 1] if numero >= MAJUSCULES else "".join(GROUPES[:numero])
    exemples = charger()[1]
    lecteur = Lecteur([*exemples, *attachees], lettres)
    print("Lecteur, vraies lettres reconnues :", " ".join(f"{c} {v:.0%}" for c, v in lecteur.reussite.items()), flush=True)
    par_lettre = {c: [x for x in exemples if x[0] == c and (c not in FACONS or FACONS[c](en_traits(x[3], x[4])))]
                  for c in lettres}
    print("Exemples :", " ".join(f"{c} {len(v)}" for c, v in par_lettre.items()), flush=True)
    refus = {AUTRE: [x for x in exemples if x[0] in JUMELLES]} if numero == MAJUSCULES else {}
    juges = lecteur, JugeGeste(par_lettre | refus)
    print("Juge du geste :", " ".join(f"{c} {v:.0%}" for c, v in juges[1].reussite.items()), flush=True)
    return par_lettre, juges


def apprendre(numero, reprise=None, seules="", graine=0, prepare=None, affiner=None, depuis=None, auto=False, avec_virages=False):
    """Renvoie True si le groupe est validé (et enregistré).

    affiner : poids des instants clés ; part du réseau validé du groupe et vise la note du réseau seul.
    """
    longueur = 3 if numero >= MAJUSCULES and not reprise and affiner is None else 1  # beaucoup de lettres nouvelles d'un coup
    prevues = GROUPES[numero - 1] if numero >= MAJUSCULES else "".join(GROUPES[:numero])
    direct = Muet() if prepare else Direct(numero, prevues, GROUPES[numero - 1], TOURS_MAX * longueur, LOTS_PAR_TOUR, LOT,
                                           "python -m ecriture.groupes " + " ".join(sys.argv[1:]), affiner=affiner)
    par_lettre, juges = prepare or preparer(numero)
    lettres, nouvelles = "".join(par_lettre), GROUPES[numero - 1]
    essai = f"groupe_{numero}" + (f"_depart_{graine}" if graine else "") + (f"_moments_{affiner:g}" if affiner is not None else "") + ("_auto" if auto else "") + ("_virages" if avec_virages else "")
    if depuis:  # un nouveau nom à chaque reprise : les essais précédents restent intacts
        n = 1
        while (ESSAIS / f"{essai}_suite{n if n > 1 else ''}_tour_01.npz").exists():
            n += 1
        essai += f"_suite{n if n > 1 else ''}"
    base = min(numero - 1, MAJUSCULES)
    avant = DOSSIER / f"groupe_{base}.npz"
    if numero > 1 and not avant.exists():
        sys.exit(f"Le groupe {base} doit d'abord être validé.")
    if affiner is not None:
        avant = ESSAIS / f"{depuis}.npz" if depuis else DOSSIER / f"groupe_{numero}.npz"
        if not avant.exists():
            sys.exit(f"{avant.name} introuvable : le groupe doit être validé, ou l'essai exister, pour être affiné.")
    if reprise:
        avant = ESSAIS / f"{essai}_tour_{reprise:02d}.npz"
    stylo = Stylo.charger(avant) if numero > 1 or reprise else Stylo("".join(sorted("".join(GROUPES[:MAJUSCULES - 1]))), graine)
    if numero == MAJUSCULES and affiner is None:
        stylo.alphabet = stylo.alphabet.upper()  # chaque majuscule part de sa minuscule
    elif numero > MAJUSCULES and not reprise and affiner is None:  # des signes sans rapport : seul le geste est repris
        stylo.alphabet = lettres
        stylo.p["C"] = np.random.default_rng(graine).normal(0, 0.3, (len(lettres), stylo.p["C"].shape[1])).astype(np.float32)
    r = np.random.default_rng(graine)
    stylo.plans = {c: planifier(v, c in ACCROCHE) for c, v in par_lettre.items()}
    e = Entraineur(stylo, graine, 1 if affiner is None else affiner, avec_virages)
    # Lettres que la personne imitée ne trace pas de la façon choisie : on les étudiera aussi « avec sa main ».
    adoptees = {c for c in lettres if not any(x[1] == PERSONNE for x in par_lettre[c])}
    # Auto-entraînement : les exemples d'écriture qui suivent les indications de forme, s'il y en a assez.
    modeles = {c: [x for x in v if respecte(c, en_traits(x[3], x[4]))] for c, v in par_lettre.items()} if auto else {}
    modeles = {c: v if len(v) >= 10 else par_lettre[c] for c, v in modeles.items()} or par_lettre
    propres = {}
    besoin = {c: 1.0 if c in nouvelles else 0.4 for c in lettres}
    debut, suite, scores, meilleur = time.time(), 0, {}, (0, None)
    direct.noter(f"Juges prêts. Le réseau part de {avant.name} ; il apprend {lettres}.")
    if affiner is not None:
        direct.noter(f"Affinage pour le réseau seul : lever, reposer et s'arrêter{', et les virages,' if avec_virages else ''} comptent {affiner:g} fois plus.")
    if auto:
        direct.noter("Exemples d'écriture conformes aux indications : " + ", ".join(
            f"{c} {len(modeles[c])}/{len(par_lettre[c])}" for c in lettres if len(modeles[c]) != len(par_lettre[c])))
    for tour in range(1, TOURS_MAX * longueur + 1):
        if auto and (tour - 1) % AUTO_TOURS == 0:
            direct.test("auto")
            guides = "".join(c for c in lettres if c in INDICATIONS)
            propres = ses_meilleurs(e.lisse, juges, guides, AUTO_FOIS, 9000 + tour, {c: bornes_de_taille(par_lettre[c]) for c in guides})
            gardes = " ".join(f"{c} {len(v)}" for c, v in propres.items())
            print(f"auto-entraînement : tracés gardés sur {AUTO_FOIS} : {gardes}", flush=True)
            direct.noter(f"Il a écrit {AUTO_FOIS} fois chaque caractère ; gardés (juges + indications) : {gardes}.")
        etude = seules if seules and tour <= TOURS_SEULES else lettres
        parts = np.array([besoin[c] for c in etude]) / sum(besoin[c] for c in etude)
        perte = 0
        pas = 0.002 if tour <= TOURS_RAPIDES * longueur and (seules or not reprise) and affiner is None else 0.0007
        direct.nouveau_tour(tour, "lettres seules" if etude != lettres else "rapide" if pas == 0.002 else "fin", pas,
                            dict(zip(etude, parts)))
        for i in range(LOTS_PAR_TOUR):
            choix = r.choice(list(etude), LOT, p=parts)
            lot = [deformer(propres[c][r.integers(len(propres[c]))] if propres.get(c) and r.random() < AUTO_PART
                            else modeles[c][r.integers(len(modeles[c]))], r) for c in choix]
            lot = [(x[0], PERSONNE, *x[2:]) if x[0] in adoptees and r.random() < 0.5 else x for x in lot]
            perte_lot = e.lot(lot, pas)
            perte += perte_lot / LOTS_PAR_TOUR
            direct.lot(i + 1, perte_lot)
        direct.test("test seul")
        seul = tester(e.lisse, juges, lettres, 100, 1000 + tour)
        pret = np.mean(list(seul.values())) > ASSEZ_BON and affiner is None  # affinage : seul le réseau compte
        if pret:
            direct.test("test avec contrôleur")
        scores = tester(e.lisse, juges, lettres, 100, 1000 + tour, controle=True) if pret else {}
        rates = " ".join(f"{c} {v:.0%}" for c, v in sorted(seul.items(), key=lambda x: x[1]) if v <= SEUIL)
        print(f"         seul : moyenne {np.mean(list(seul.values())):.1%}, sous la barre : {rates or 'aucune'}")
        print(f"tour {tour:2d}{' seules' if etude != lettres else ''}  erreur {perte:6.3f}  " + " ".join(f"{c} {v:.0%}" for c, v in scores.items())
              + f"  {time.time() - debut:.0f} s", flush=True)
        direct.fin_tour(tour, perte, seul, scores, e.lisse)
        ESSAIS.mkdir(parents=True, exist_ok=True)
        e.lisse.sauver(ESSAIS / f"{essai}_tour_{tour:02d}.npz")
        if np.mean(list(seul.values())) > meilleur[0]:
            meilleur = (float(np.mean(list(seul.values()))), tour)
        # Correction : une lettre ratée revient plus souvent au tour suivant.
        besoin = {c: (1.0 if c in nouvelles else 0.4) + 4 * (1 - v) for c, v in seul.items()}
        notes = seul if affiner is not None else scores if pret else {}
        suite = suite + 1 if notes and min(notes.values()) > SEUIL else 0
        if suite >= 3 and (tour >= 10 or reprise):
            # Nouveaux tracés, jamais utilisés pour décider.
            direct.test("examen")
            direct.noter("Trois tours de suite au-dessus de 95 % : examen sur 200 tracés neufs par lettre.")
            seul = tester(e.lisse, juges, lettres, 200, 7 + graine)
            print("Examen, réseau seul :", " ".join(f"{c} {v:.1%}" for c, v in seul.items()), flush=True)
            if affiner is not None:
                direct.examen(seul, {})
                if min(seul.values()) > SEUIL:
                    e.lisse.sauver(ESSAIS / f"{essai}_valide.npz")
                    (ESSAIS / f"{essai}_valide.json").write_text(json.dumps({"lettres": lettres, "seul": seul}), "utf-8")
                    direct.finir("valide", f"Réseau seul validé : {essai}_valide.npz (le réseau validé n'est pas remplacé).")
                    return True
                direct.noter("Examen raté : une lettre reste sous 95 % sans contrôleur. L'affinage continue.")
                suite = 0
                continue
            examen = tester(e.lisse, juges, lettres, 200, 7 + graine, controle=True)
            print("Examen final, avec contrôleur :", " ".join(f"{c} {v:.1%}" for c, v in examen.items()), flush=True)
            direct.examen(seul, examen)
            if min(examen.values()) > SEUIL:
                DOSSIER.mkdir(exist_ok=True)
                if prepare:  # plusieurs départs : le parent choisit et enregistre
                    return examen, seul, e.lisse
                e.lisse.sauver(DOSSIER / f"groupe_{numero}.npz")
                (DOSSIER / f"groupe_{numero}.json").write_text(json.dumps({"lettres": lettres, "examen": examen, "seul": seul}), "utf-8")
                print(f"Groupe {numero} validé par les juges.", flush=True)
                direct.finir("valide", f"Groupe {numero} validé et enregistré.")
                return True
            direct.noter("Examen raté : une lettre reste sous 95 %. L'entraînement continue.")
            suite = 0
    print(f"Groupe {numero} non validé : il reste des lettres sous {SEUIL:.0%}.", flush=True)
    if meilleur[1]:
        print(f"Meilleur tour pour le réseau seul : {meilleur[1]} ({meilleur[0]:.1%}), {essai}_tour_{meilleur[1]:02d}.npz", flush=True)
        direct.noter(f"Meilleur tour pour le réseau seul : {meilleur[1]} ({meilleur[0]:.1%} en moyenne).")
    direct.finir("echec", f"Fin des {TOURS_MAX * longueur} tours : groupe non validé.")
    return False


def _depart(numero, graine, prepare, reponses):
    ESSAIS.mkdir(parents=True, exist_ok=True)
    sys.stdout = open(ESSAIS / f"journal_{numero}_{graine}.txt", "w", encoding="utf-8")
    reponses.put((graine, apprendre(numero, graine=graine, prepare=prepare)))


def plusieurs_departs(numero, nombre):
    """Lance `nombre` entraînements à la fois. Le premier validé passe un examen de plus, sur des tracés neufs."""
    prepare = preparer(numero)
    reponses = multiprocessing.Queue()
    departs = [multiprocessing.Process(target=_depart, args=(numero, g, prepare, reponses), daemon=True) for g in range(nombre)]
    for d in departs:
        d.start()
    try:
        for _ in departs:
            graine, reussite = reponses.get()
            print(f"Départ {graine} :", "validé" if reussite else "non validé", flush=True)
            if not reussite:
                continue
            _, seul, stylo = reussite
            examen = tester(stylo, prepare[1], "".join(prepare[0]), 200, 5000 + graine, controle=True)
            print("Examen de confirmation :", " ".join(f"{c} {v:.1%}" for c, v in examen.items()), flush=True)
            if min(examen.values()) > SEUIL:
                stylo.sauver(DOSSIER / f"groupe_{numero}.npz")
                (DOSSIER / f"groupe_{numero}.json").write_text(
                    json.dumps({"lettres": "".join(prepare[0]), "examen": examen, "seul": seul}), "utf-8")
                print(f"Groupe {numero} validé par les juges.", flush=True)
                return True
    finally:
        for d in departs:
            d.terminate()
    print(f"Groupe {numero} non validé.", flush=True)
    return False


if __name__ == "__main__":
    a = sys.argv[1:]
    avec_virages = "--virages" in a  # les virages (changements de sens de la courbe) comptent aussi parmi les moments clés
    a = [x for x in a if x != "--virages"]
    if len(a) in (3, 4) and a[1] == "--auto" and a[0] in map(str, range(MAJUSCULES - 1, len(GROUPES) + 1)):
        sys.exit(0 if apprendre(int(a[0]), affiner=float(a[2]), auto=True, depuis=a[3] if len(a) == 4 else None, avec_virages=avec_virages) else 1)
    if len(a) in (3, 4) and a[1] == "--affiner" and a[0] in map(str, range(MAJUSCULES - 1, len(GROUPES) + 1)):
        sys.exit(0 if apprendre(int(a[0]), affiner=float(a[2]), depuis=a[3] if len(a) == 4 else None, avec_virages=avec_virages) else 1)
    if len(a) == 3 and a[1] == "--departs" and a[0] in map(str, range(1, len(GROUPES) + 1)) and a[2] in ("2", "3", "4"):
        sys.exit(0 if plusieurs_departs(int(a[0]), int(a[2])) else 1)
    if len(a) not in (1, 2, 3) or a[0] not in map(str, range(1, len(GROUPES) + 1)) or not all(q.isdigit() for q in a[1:2]) or (
            len(a) == 3 and not set(a[2]) <= set("".join(GROUPES[:int(a[0])]))):
        sys.exit(__doc__)
    sys.exit(0 if apprendre(int(a[0]), *map(int, a[1:2]), *a[2:]) else 1)

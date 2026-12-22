"""Les gestes d'entraînement : UJI Pen Characters v2, des caractères tracés au stylet par 60 personnes.

F. Prat, M. J. Castro, D. Llorens, A. Marzal et J. M. Vilar, licence CC BY 4.0.
https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2

Repère : la ligne d'écriture est à y = 0, le haut d'un « x » à y = 1, y monte. L'encre commence à x = 0.
"""
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from ecriture import majuscules, signes

ARCHIVE = Path(__file__).with_name("uji.zip")
ADRESSE = "https://archive.ics.uci.edu/static/public/177/uji+pen+characters+version+2.zip"
PAS = 0.15        # distance entre deux points, en hauteur de « x »
MAX_POINTS = 110
TRACE, LEVE, FIN = 0, 1, 2  # ce que fait le stylo après avoir atteint un point
SANS_JAMBE = "aceimnorsuvwxz"


def lire(archive=ARCHIVE):
    """{(caractère, personne, essai): [trait, ...]}, un trait étant un tableau de points (x, y)."""
    if not archive.exists():
        partiel = archive.with_suffix(".partiel")
        urllib.request.urlretrieve(ADRESSE, partiel)
        partiel.replace(archive)
    with zipfile.ZipFile(archive) as z:
        lignes = z.read("ujipenchars2.txt").decode("utf-8").splitlines()
    brut, courant = {}, None
    for ligne in lignes:
        mots = ligne.split()
        if not mots or mots[0] == "//":
            continue
        if mots[0] == "WORD":
            personne, essai = mots[2].rsplit("-", 1)
            courant = brut[mots[1], int(personne[-2:]) - 1, int(essai)] = []
        elif mots[0] == "POINTS":
            points = np.array(mots[3:], float).reshape(-1, 2) * [1, -1]
            courant.append(points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]])
    return brut


def redresser(brut):
    """Met toutes les personnes à la même échelle, posées sur la même ligne."""
    for personne in {p for _, p, _ in brut}:
        cles = [c for c in brut if c[1] == personne]
        corps = [np.vstack(brut[c])[:, 1] for c in cles if c[0] in SANS_JAMBE]
        bas = np.median([y.min() for y in corps])
        hauteur = np.median([y.max() for y in corps]) - bas
        for c in cles:
            brut[c] = [(t - [0, bas]) / hauteur for t in brut[c]]
    return brut


def _separer_accent(traits, nombre):
    """Sépare le corps d'une lettre de ses `nombre` traits d'accent, ou None si c'est ambigu."""
    if len(traits) <= nombre:
        return None
    ordre = sorted(range(len(traits)), key=lambda i: traits[i][:, 1].mean())
    corps = [traits[i] for i in sorted(ordre[:-nombre])]
    accent = [traits[i] for i in sorted(ordre[-nombre:])]
    if min(a[:, 1].mean() for a in accent) < np.vstack(corps)[:, 1].max() - 0.1:
        return None
    return corps, accent


def _centre(traits):
    p = np.vstack(traits)
    return (p.min(0) + p.max(0)) / 2


def ajouter_accents_francais(car):
    """Le jeu est espagnol : on compose à è ê ë ç... avec les gestes de la même personne."""
    nouveaux = {}
    for (c, personne, essai), traits in car.items():
        if c in "áéíóúÁÉÍÓÚ" and (parts := _separer_accent(traits, 1)):
            corps, (aigu,) = parts
            i = "áéíóúÁÉÍÓÚ".index(c)
            milieu = _centre([aigu])
            grave = (aigu - milieu) * [-1, 1] + milieu
            if "àè_òùÀÈ_ÒÙ"[i] not in "_òÒ":
                nouveaux["àè_òùÀÈ_ÒÙ"[i], personne, essai] = corps + [grave]
            # Circonflexe : l'accent aigu en montant, puis son reflet en descendant.
            montee = aigu if aigu[0, 1] < aigu[-1, 1] else aigu[::-1]
            sommet = montee[-1]
            chapeau = np.vstack([montee, ((montee - sommet) * [-1, 1] + sommet)[::-1][1:]])
            chapeau = (chapeau - _centre([chapeau])) * 0.8 + [_centre(corps)[0], milieu[1]]
            nouveaux["âêîôûÂÊÎÔÛ"[i], personne, essai] = corps + [chapeau]
            u = car.get(("ü" if c.islower() else "Ü", personne, essai))
            if "_ëï__" [i % 5] != "_" and u and (points := _separer_accent(u, 2)):
                decalage = [_centre(corps)[0] - _centre(points[1])[0], 0]
                nouveaux["_ëï___ËÏ__"[i], personne, essai] = corps + [t + decalage for t in points[1]]
        elif c in "cC":
            virgule = car.get((",", personne, essai))
            if virgule:
                tout, v = np.vstack(traits), np.vstack(virgule)
                place = [_centre(traits)[0] - _centre(virgule)[0], tout[:, 1].min() - v[:, 1].max()]
                nouveaux["ç" if c == "c" else "Ç", personne, essai] = traits + [t + place for t in virgule]
    return {**car, **nouveaux}


def accents_seuls(car):
    """Détache les accents de leurs lettres : le réseau les apprend seuls."""
    for source, signe, nombre in (("éáóú", "´", 1), ("èàù", "`", 1), ("êâôû", "^", 1), ("ü", "¨", 2)):
        for (c, personne, essai), traits in list(car.items()):
            if c in source and (parts := _separer_accent(traits, nombre)):
                car[signe, personne, essai + 2 * source.index(c)] = parts[1]
    for (c, personne, essai), traits in list(car.items()):
        if c == "%" and len(traits) == 3:  # le % est composé d'un petit rond, d'une barre et d'un petit rond
            rond, barre, _ = signes.ranger(c, traits)
            car["°", personne, essai], car["/", personne, essai] = [rond], [barre]
    return car


def espacer(trait, pas=PAS):
    """Replace les points à distance régulière. Un trait minuscule devient un simple point."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(trait, axis=0).T))]
    if d[-1] < pas * 0.7:
        return trait.mean(0, keepdims=True)
    s = np.linspace(0, d[-1], max(1, round(d[-1] / pas)) + 1)
    return np.stack([np.interp(s, d, trait[:, k]) for k in (0, 1)], 1)


def en_sequence(traits):
    """Traits -> (positions, états) : où va le stylo, et ce qu'il fait ensuite."""
    traits = [espacer(t) for t in traits]
    etats = np.concatenate([[TRACE] * (len(t) - 1) + [LEVE] for t in traits])
    etats[-1] = FIN
    pos = np.vstack(traits)
    return pos - [pos[:, 0].min(), 0], etats


def en_traits(pos, etats):
    coupes = np.flatnonzero(etats[:-1] != TRACE) + 1
    return np.split(pos, coupes)


def croisement(a, b):
    """Où deux traits se coupent, le long de chacun (0 = début, 1 = fin), ou None."""
    for i, (p, r) in enumerate(zip(a[:-1], np.diff(a, axis=0))):
        for j, (q, s) in enumerate(zip(b[:-1], np.diff(b, axis=0))):
            d = r[0] * s[1] - r[1] * s[0]
            if abs(d) > 1e-9:
                t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / d
                u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / d
                if 0 <= t <= 1 and 0 <= u <= 1:
                    return (i + t) / (len(a) - 1), (j + u) / (len(b) - 1)
    return None


def l_choisi(traits):
    """l : une seule boucle, étroite, qui finit sur la ligne."""
    return bool(boucle_choisie(traits) and recoupes(traits[0]) == 1 and np.ptp(traits[0][:, 0]) <= 1.0
                and traits[0][:, 1].min() > -0.5)


def recoupes(t):
    """Combien de fois un trait se recoupe lui-même."""
    if len(t) < 4:
        return 0
    p, d = t[:-1], np.diff(t, axis=0)
    i, j = np.triu_indices(len(p), 2)
    det = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
    e = p[j] - p[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (e[:, 0] * d[j, 1] - e[:, 1] * d[j, 0]) / det
        b = (e[:, 0] * d[i, 1] - e[:, 1] * d[i, 0]) / det
    return int(((np.abs(det) > 1e-9) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)).sum())


def x_choisi(traits):
    """Une seule façon de faire le x : \\ en descendant, puis / en descendant, croisés vers le milieu."""
    if len(traits) != 2:
        return False
    (dx1, dy1), (dx2, dy2) = (t[-1] - t[0] for t in traits)
    c = croisement(*traits)
    return bool(dx1 > 0 > dy1 and dx2 < 0 and dy2 < 0 and c and max(abs(c[0] - .5), abs(c[1] - .5)) < .25)


def boucle_choisie(traits):
    """Base du l et du f : un seul trait, qui part du bas et fait une boucle."""
    return bool(len(traits) == 1 and traits[0][0, 1] < 0.9 and traits[0][:, 1].max() > 1.2)


def f_choisi(traits):
    """f : la boucle du l, puis une seconde boucle sous la ligne, tournée du même côté, et une sortie basse."""
    if not boucle_choisie(traits):
        return False
    t = traits[0]
    bas = t[:, 1].argmin()
    virage = t[max(0, bas - 4):bas + 5]
    (ax, ay), (bx, by) = virage[len(virage) // 2] - virage[0], virage[-1] - virage[len(virage) // 2]
    return bool(recoupes(t) == 2 and t[bas, 1] < -0.4 and ax * by - ay * bx < 0 and -0.1 <= t[-1, 1] <= 0.7)


def t_choisi(traits):
    """t : la grande barre en descendant, puis la petite barre de gauche à droite, posée dessus."""
    if len(traits) != 2:
        return False
    barre, petite = traits
    return bool(barre[0, 1] > 1.1 and barre[-1, 1] < 0.7 and petite[-1, 0] - petite[0, 0] > 0.3
                and croisement(barre, petite))


def h_choisi(traits):
    """h : un seul trait, qui part du haut."""
    return bool(len(traits) == 1 and traits[0][0, 1] > 1.1)


def c_choisi(traits):
    """c : un seul trait, qui part du haut et ne se recoupe pas."""
    return bool(len(traits) == 1 and traits[0][0, 1] > 0.6 and traits[0][-1, 1] < 0.6 and recoupes(traits[0]) == 0)


def s_choisi(traits):
    """s : comme le c, mais il finit sur la ligne, à gauche de son départ."""
    return bool(c_choisi(traits) and traits[0][-1, 1] > -0.3 and traits[0][-1, 0] < traits[0][0, 0])


def g_choisi(traits):
    """g : un seul trait, qui part du haut ; la queue remonte à droite en faisant une boucle."""
    if len(traits) != 1:
        return False
    t = traits[0]
    bas = t[t[:, 1].argmin()]
    return bool(t[0, 1] > 0.5 and bas[1] < -0.4 and t[-1, 1] > bas[1] + 0.4 and t[-1, 0] > bas[0]
                and 1 <= recoupes(t) <= 2)


def j_choisi(traits):
    """j : une barre qui part du haut et finit en crochet à gauche, sans boucle, puis le point."""
    if len(traits) != 2:
        return False
    t, point = traits
    return bool(0.5 < t[0, 1] and t[:, 1].min() < -0.4 and t[-1, 0] < t[0, 0] and recoupes(t) == 0
                and np.ptp(point, axis=0).max() < 0.4 and point[:, 1].min() > t[0, 1])


def montees(t, seuil=0.25):
    """Suite des sommets (H) et des creux (B) d'un trait, départ et arrivée compris. Un n donne HBH, un m HBHBH."""
    suite, haut, bas, sens = "", t[0, 1], t[0, 1], 0
    for y in t[:, 1]:
        haut, bas = max(haut, y), min(bas, y)
        if sens >= 0 and y < haut - seuil:
            suite, sens, bas = suite + "H", -1, y
        elif sens <= 0 and y > bas + seuil:
            suite, sens, haut = suite + "B", 1, y
    return suite


def en_montees(modele, fin_haute, depart=(-9, 9), haut=(-9, 9), bas=(-9, 9)):
    """Un seul trait, avec exactement cette suite de sommets et de creux.

    `depart`, `haut` et `bas` bornent la hauteur du premier point, du plus haut et du plus bas.
    """
    def choisi(traits):
        if len(traits) != 1:
            return False
        y = traits[0][:, 1]
        return bool(montees(traits[0]) == modele and (y[-1] > 0.5) == fin_haute and depart[0] < y[0] < depart[1]
                    and haut[0] < y.max() < haut[1] and bas[0] < y.min() < bas[1])
    return choisi


def en_deux_traits(premier, second, depart, fin):
    """Deux traits avec ces suites de sommets et de creux ; `depart` et `fin` bornent leurs hauteurs."""
    return lambda traits: bool(len(traits) == 2 and montees(traits[0]) == premier and montees(traits[1]) == second
                               and depart[0] < traits[0][0, 1] < depart[1] and fin[0] < traits[1][-1, 1] < fin[1])


def z_choisi(traits):
    """z : le zigzag, puis la petite barre qui le traverse."""
    return en_deux_traits("H", "", (0.5, 1.3), (0, 1))(traits) and croisement(*traits) is not None


def q_choisi(traits):
    """q : le rond et la queue sous la ligne, d'un seul trait, sans barre."""
    return en_montees("HBH", False, depart=(0.4, 1.2), bas=(-9, -0.4))(traits) and bool(traits[0][-1, 1] < -0.3)


def sans_barre(traits):
    """Le jeu est espagnol : beaucoup y barrent la queue du q. On enlève cette petite barre, on garde le reste du geste."""
    if len(traits) == 2:
        largeur, hauteur = np.abs(traits[1][-1] - traits[1][0])
        if largeur > hauteur and croisement(*traits) is not None:
            return traits[:1]
    return traits


# Lettres que l'on trace de plusieurs façons : le réseau n'en apprend qu'une, sinon il hésite entre elles.
FACONS = {"x": x_choisi, "l": l_choisi, "f": f_choisi, "t": t_choisi, "h": h_choisi,
          "c": c_choisi, "s": s_choisi, "g": g_choisi, "j": j_choisi,
          "m": en_montees("HBHBH", False), "n": en_montees("HBH", False),
          "v": en_montees("HB", True), "w": en_montees("HBHB", True),
          "b": en_montees("HBH", False, depart=(1.2, 9), bas=(-0.5, 9)),           # la barre, puis le ventre
          "d": en_montees("HBH", False, depart=(0.4, 1.2), haut=(1.3, 9), bas=(-0.5, 9)),  # le ventre, puis la barre
          "p": en_montees("HBH", False, depart=(0.4, 1.5), bas=(-9, -0.4)),        # la barre, puis le ventre
          "r": en_montees("HB", True, depart=(0.6, 9), bas=(-0.5, 9)),
          "u": en_montees("HBH", False, depart=(0.6, 9), haut=(0, 1.5), bas=(-0.5, 9)),
          "k": en_deux_traits("HB", "H", (1.0, 9), (-0.35, 0.5)),                  # barre et bras, puis la jambe
          "y": en_montees("HBHB", False, depart=(0.5, 9), bas=(-9, -0.4)),
          "z": z_choisi, "q": q_choisi, **majuscules.FACONS, **signes.FACONS}


def charger():
    """(alphabet, exemples) ; un exemple = (caractère, personne, essai, positions, états)."""
    car = accents_seuls(ajouter_accents_francais(redresser(lire())))
    exemples = []
    for (c, personne, essai), traits in sorted(car.items()):
        pos, etats = en_sequence(sans_barre(traits) if c == "q" else signes.ranger(c, majuscules.ranger(c, traits)))
        if len(pos) <= MAX_POINTS:
            exemples.append((c, personne, essai, pos.astype(np.float32), etats))
    return "".join(sorted({e[0] for e in exemples})), exemples

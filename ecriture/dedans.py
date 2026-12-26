"""Ce qui se passe dans le réseau des liaisons pendant qu'il apprend, enregistré pour la page `entrainement.html`.

Rien n'est simulé : ce sont les valeurs de l'entraînement en cours.
"""
import numpy as np

from ecriture.liaisons import JOURNAL, PAS, assembler, couper
from ecriture.reseau import RHO_MAX, SIGMA_MIN, softmax
from ecriture.traits import FIN, TRACE

POIDS = JOURNAL.with_name("poids")
ORDRE = "C", "S", "W", "b", "V", "bv"
CACHES = {"l'endroit où arriver": [4, 7], "la direction d'arrivée": [8, 9], "le creux à atteindre": [2],
          "la place à laisser": [3], "son dernier mouvement": [0, 1], "sa position": [5, 6]}  # cases de l'entrée
MONTRES = 6  # poids détaillés à chaque pas


def choisir_exemple(liaisons, mot, hauteurs, graine=0):
    """La vraie liaison suivie pendant tout l'entraînement : le début du premier mot du test, ni courte ni longue."""
    r = np.random.default_rng(graine)
    possibles = [x for x in liaisons if x[0] + x[1] == mot[:2]] or liaisons
    coupes = [e for x in possibles for e in [couper(x, r, hauteurs)] if e]
    milieu = np.median([len(c) for _, c in coupes])
    return min(coupes, key=lambda e: abs(len(e[1]) - milieu))


def regarder(stylo, q, c):
    """Point par point : ce que le réseau prédit le long du chemin `c`, ce qu'il fallait faire, et son erreur."""
    lot, p, pas = assembler(stylo, [(q, c)]), stylo.p, []
    unite = PAS
    fixe = np.hstack([p["C"][lot["car"]], p["S"][lot["style"]]])
    h = m = np.zeros((1, p["V"].shape[0]), np.float32)
    for t in range(len(c) - 1):
        h, m, portes = stylo._pas(np.hstack([lot["x"][t], fixe]), h, m)
        parts, mx, my, ex, ey, tr, s = (v[0] for v in stylo._decouper(h @ p["V"] + p["bv"]))
        parts, fin, sx, sy, rho = softmax(parts), softmax(s), ex + SIGMA_MIN, ey + SIGMA_MIN, RHO_MAX * tr
        zx, zy = (lot["y"][t, 0, 0] - mx) / sx, (lot["y"][t, 0, 1] - my) / sy
        densite = parts * np.exp(-(zx ** 2 + zy ** 2 - 2 * rho * zx * zy) / (2 * (1 - rho ** 2))) / (2 * np.pi * sx * sy * np.sqrt(1 - rho ** 2))
        etat = FIN if t == len(c) - 2 else TRACE
        pas.append({"pos": c[t], "vrai": c[t + 1], "parts": parts, "centres": c[t] + np.stack([mx, my], 1) * unite,
                    "largeurs": np.stack([sx, sy], 1) * unite, "pente": rho, "fin": fin[FIN], "neurones": h[0],
                    "garde": portes[2].mean(), "ecrit": portes[1].mean(),
                    "erreur": -np.log(densite.sum() + 1e-20) - np.log(fin[etat] + 1e-12)})
    return pas


def pas_au_ralenti(entraineur, exemples, pas):
    """Un vrai pas d'entraînement, dont le premier exemple est suivi de près. Renvoie (perte, ce qui s'est passé)."""
    stylo, (q, c) = entraineur.stylo, exemples[0]
    avant, points = {k: v.copy() for k, v in stylo.p.items()}, regarder(stylo, q, c)
    perte = entraineur.corriger(assembler(stylo, exemples), pas)
    apres = regarder(stylo, q, c)
    forces = np.concatenate([np.abs(entraineur.gradient[k]).ravel() for k in ORDRE])
    debuts, poids = np.cumsum([0] + [avant[k].size for k in ORDRE]), []
    for n in np.argsort(-forces)[:MONTRES]:
        k = int(np.searchsorted(debuts, n, "right")) - 1
        nom, i = ORDRE[k], np.unravel_index(n - debuts[k], avant[ORDRE[k]].shape)
        poids.append([nom, int(i[0]), int(i[1]) if len(i) > 1 else 0, *(float(v[nom][i]) for v in (avant, entraineur.gradient, stylo.p))])
    bouges = float(np.mean(np.concatenate([(stylo.p[k] != avant[k]).ravel() for k in ORDRE])))
    return perte, {"paire": q["a"] + q["b"], "points": [{k: v for k, v in p.items() if k not in ("neurones", "garde", "ecrit")} for p in points],
                   "avant": np.mean([p["erreur"] for p in points]), "apres": np.mean([p["erreur"] for p in apres]),
                   "lot": len(exemples), "poids": poids, "bouges": bouges}


def activite(stylo, q, chemin):
    """Les neurones pendant que le réseau trace lui-même `chemin`."""
    return [{k: p[k] for k in ("pos", "vrai", "neurones", "garde", "ecrit")} for p in regarder(stylo, q, chemin)]


def influence(stylo, lot, au_plus=200):
    """Ce qui compte pour lui : de combien l'erreur monte quand on lui cache une information, sur des gestes jamais vus.

    Cacher, c'est mélanger cette information entre les exemples : il reçoit celle d'un autre. Sans mémoire, chaque point est
    pour lui le premier.
    """
    lot = {k: v[:, :au_plus] if v.ndim > 1 else v[:au_plus] for k, v in lot.items()}
    r, vus = np.random.default_rng(0), lot["masque"] > 0
    erreur = lambda x: sum(stylo.perte(x, gradients=False)[:2])
    normale, monte = erreur(lot), {}
    for nom, cases in CACHES.items():
        x = lot["x"].copy()
        melange = x[vus]
        melange[:, cases] = melange[r.permutation(len(melange))][:, cases]
        x[vus] = melange
        monte[nom] = erreur({**lot, "x": x}) - normale
    for nom, k in (("la lettre suivante", "car"), ("la première lettre", "style")):
        monte[nom] = erreur({**lot, k: r.permutation(lot[k])}) - normale
    T = len(lot["x"])
    a_plat = {k: v.reshape(1, -1, *v.shape[2:]) if v.ndim > 1 else np.tile(v, T) for k, v in lot.items()}
    monte["sa mémoire"] = erreur(a_plat) - normale
    return monte


def changement(avant, apres):
    """De combien les poids ont changé, en part de leur taille moyenne."""
    ecart, taille = (sum(float(np.abs(f(k)).sum()) for k in ORDRE) for f in (lambda k: apres[k] - avant[k], lambda k: avant[k]))
    return ecart / taille


def garder_poids(stylo, tour):
    """Tous les poids, en entiers sur 16 bits, dans un fichier par tour. Renvoie l'échelle de chaque partie."""
    POIDS.mkdir(parents=True, exist_ok=True)
    parties, morceaux = [], []
    for k in ORDRE:
        v = stylo.p[k]
        echelle = float(np.abs(v).max() or 1) / 32767
        parties.append([k, *(v.shape if v.ndim == 2 else (1, len(v))), echelle])
        morceaux.append(np.round(v / echelle).astype("<i2").tobytes())
    (POIDS / f"tour_{tour}.bin").write_bytes(b"".join(morceaux))
    return parties


def simple(v, chiffres=4):
    """Prêt pour le JSON, arrondi."""
    if isinstance(v, dict):
        return {k: simple(x, chiffres) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [simple(x, chiffres) for x in v]
    if isinstance(v, np.ndarray):
        return simple(v.tolist(), chiffres)
    return float(f"{float(v):.{chiffres}g}") if isinstance(v, (float, np.floating)) else v

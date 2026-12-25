"""Les indications de forme de Lonny, mesurables : elles servent seulement à l'entraînement.

Pendant l'auto-entraînement, on garde les tracés du réseau (et les exemples d'écriture) qui les respectent ;
le réseau s'entraîne dessus et s'en imprègne. Quand il écrit ensuite, aucune de ces règles n'intervient :
contrairement au contrôleur, elles ne touchent jamais au tracé.

- 0 : bien rond et ovale, fermé.
- 8 : la boucle du bas grosse, celle du haut environ 1,5 fois plus petite.
- o : le tracé ne sort jamais de la boucle (pas de queue).
- p : la jambe bien droite.
- x : deux traits (il lève le stylo).
- s : aucun trait parasite : le trait ne se recoupe pas.
"""
import numpy as np


def croisement(t, marge=0.2):
    """Hauteur du point où le trait se recoupe, loin du haut et du bas ; None s'il ne se recoupe pas."""
    bas, haut = t[:, 1].min(), t[:, 1].max()
    for i in range(len(t) - 1):
        a, b = t[i], t[i + 1]
        c, d = t[i + 3:-1], t[i + 4:]  # segments non voisins
        if not len(c):
            break
        den = (b[0] - a[0]) * (d[:, 1] - c[:, 1]) - (b[1] - a[1]) * (d[:, 0] - c[:, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((c[:, 0] - a[0]) * (d[:, 1] - c[:, 1]) - (c[:, 1] - a[1]) * (d[:, 0] - c[:, 0])) / den
            v = ((c[:, 0] - a[0]) * (b[1] - a[1]) - (c[:, 1] - a[1]) * (b[0] - a[0])) / den
        for k in np.flatnonzero((np.abs(den) > 1e-12) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)):
            y = a[1] + u[k] * (b[1] - a[1])
            if bas + marge * (haut - bas) < y < haut - marge * (haut - bas):
                return y
    return None


def boucles_du_8(traits):
    """Taille de la boucle du bas divisée par celle du haut ; None si le tracé ne se recoupe pas."""
    t = np.vstack(traits)
    y = croisement(t)
    return None if y is None else (y - t[:, 1].min()) / (t[:, 1].max() - y)


def ovale(traits):
    """(hauteur / largeur, écart entre le début et la fin rapporté à la hauteur)."""
    t = np.vstack(traits)
    h, w = np.ptp(t[:, 1]), np.ptp(t[:, 0])
    return h / max(w, 1e-9), np.hypot(*(t[-1] - t[0])) / max(h, 1e-9)


def sortie_de_boucle(traits):
    """(écart entre la fin et le départ, dépassement de la fin hors de la boucle), rapportés à la hauteur.
    La boucle : les trois premiers quarts du tracé."""
    t = np.vstack(traits)
    h = max(np.ptp(t[:, 1]), 1e-9)
    boucle = t[:max(3, int(len(t) * 0.75))]
    depasse = np.maximum(0, np.maximum(boucle.min(0) - t[-1], t[-1] - boucle.max(0))).max()
    return np.hypot(*(t[-1] - t[0])) / h, depasse / h


def jambe(traits):
    """(écart maximal à la ligne droite de la descente, rapporté à sa longueur ; inclinaison en degrés).
    La descente va du départ du premier trait à son point le plus bas."""
    t = traits[0]
    seg = t[:int(np.argmin(t[:, 1])) + 1]
    if len(seg) < 3:
        return 1.0, 90.0
    v = seg[-1] - seg[0]
    n = max(np.hypot(*v), 1e-9)
    ecart = np.abs(v[0] * (seg[:, 1] - seg[0, 1]) - v[1] * (seg[:, 0] - seg[0, 0])) / n
    return ecart.max() / n, abs(np.degrees(np.arctan2(v[0], -v[1])))


def _o(traits):
    fin, depasse = sortie_de_boucle(traits)
    return len(traits) == 1 and fin < 0.35 and depasse < 0.05


def _p(traits):
    ecart, pente = jambe(traits)
    return ecart < 0.05 and pente < 12


def _s(traits):
    return len(traits) == 1 and croisement(traits[0], marge=0.0) is None


def _huit(traits):
    r = boucles_du_8(traits)
    return r is not None and 1.2 <= r <= 2.0


def _zero(traits):
    rapport, ouverture = ovale(traits)
    return len(traits) == 1 and 1.25 <= rapport <= 1.9 and ouverture < 0.3


INDICATIONS = {"8": _huit, "0": _zero, "o": _o, "p": _p, "x": lambda traits: len(traits) == 2, "s": _s}


def respecte(c, traits):
    """Le tracé suit-il les indications du caractère c ? Vrai s'il n'y en a pas."""
    return INDICATIONS[c](traits) if c in INDICATIONS else True

"""Les chiffres, la ponctuation et les accents : façon de tracer, ordre des traits, et pose des accents.

Un accent est un signe comme un autre : le réseau l'apprend seul, puis on le pose sur une lettre déjà apprise.
"""
import unicodedata

import numpy as np

from ecriture.majuscules import _boucle, _depart_en_haut, _facon, _haut, _plat, _vers_la_droite

ACCENTS = "´`^¨"
CHIFFRES = "0123456789"
PONCTUATION = ".,;:!?'\"-()€°/" + ACCENTS
MARQUES = {"\u0301": "´", "\u0300": "`", "\u0302": "^", "\u0308": "¨", "\u0327": ","}  # la cédille est une virgule
ACCENTUEES = "àâäçéèêëîïôöùûüÿÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸ"
RONDS = ((-0.33, 0.46), (0.33, -0.45))  # place des deux ronds du %, depuis le milieu de sa barre
POINT = 0.3              # un trait plus petit que ça est un point
ECART_ACCENT = 0.38      # entre le haut de la lettre et le bas de l'accent (médiane des vraies lettres accentuées)
COTES = {"´": 0.37, "`": -0.2}  # décalage de côté : mesuré pour l'aigu, choisi pour le grave (absent du jeu espagnol)


def decomposer(c):
    """« é » -> « e´ », « ç » -> « c, », « % » -> « °/° » ; les autres caractères ne changent pas."""
    if c == "%":
        return "°/°"
    base, *marques = unicodedata.normalize("NFD", c)
    return base + "".join(MARQUES.get(m, m) for m in marques)


def composer(signe, dessins):
    """Les traits d'un caractère, à partir de ceux de ses morceaux (voir `decomposer`)."""
    if signe == "°/°":
        rond, barre, autre = dessins
        centre = lambda traits: (np.vstack(traits).min(0) + np.vstack(traits).max(0)) / 2
        poser = lambda traits, ecart: [t - centre(traits) + centre(barre) + ecart for t in traits]
        return poser(rond, RONDS[0]) + barre + poser(autre, RONDS[1])
    return poser_accent(*dessins, signe[1]) if len(signe) > 1 else dessins[0]


def poser_accent(lettre, accent, signe):
    """Pose les traits de l'accent sur ceux de la lettre. Le i perd son point."""
    if signe != "," and len(lettre) == 2 and np.ptp(lettre[1], axis=0).max() < POINT:
        lettre = lettre[:1]
    corps, marque = np.vstack(lettre), np.vstack(accent)
    milieu = (corps[:, 0].min() + corps[:, 0].max() - marque[:, 0].min() - marque[:, 0].max()) / 2
    if signe == ",":
        dy = corps[:, 1].min() - marque[:, 1].max() + 0.05
    else:
        dy = corps[:, 1].max() + ECART_ACCENT - marque[:, 1].min()
    return lettre + [t + [milieu + COTES.get(signe, 0), dy] for t in accent]


def ranger(c, traits):
    """Un ordre unique pour les traits, et de vrais points à la place des petits gribouillis."""
    if c in ".!?;:¨":
        traits = [t.mean(0, keepdims=True) if np.ptp(t, axis=0).max() < POINT else t for t in traits]
    if c in ";:" and len(traits) == 2:
        return sorted(traits, key=lambda t: -t[:, 1].mean())
    if c in "¨\"" and len(traits) == 2:
        return sorted(traits, key=lambda t: t[:, 0].mean())
    if c == "5" and len(traits) == 2:
        return sorted(traits, key=lambda t: -np.ptp(t[:, 1]))
    if c == "%" and len(traits) == 3:  # le rond du haut, la barre, le rond du bas
        barre, *ronds = sorted(traits, key=lambda t: -np.hypot(*(t[-1] - t[0])))
        haut, bas = sorted(ronds, key=lambda t: -t[:, 1].mean())
        return [haut, barre, bas]
    if c == "€" and len(traits) == 3:
        corps, *barres = sorted(traits, key=lambda t: -np.ptp(t[:, 1]))
        return [corps] + sorted(barres, key=lambda t: -t[:, 1].mean())
    return traits


def _point(t):
    return len(t) == 1


def _vers_la_gauche(t):
    """Le trait part vers la gauche et se referme : un seul sens pour les ronds et le 8."""
    return t[max(1, len(t) // 8), 0] < t[0, 0] and np.hypot(*(t[-1] - t[0])) < 0.45


def _signe(*suites, bon=lambda *t: True, haut=(-9, 9)):
    return _facon(*suites, bon=bon, hauteurs=haut, bas=-1)


CHIFFRE = (1.0, 2.1)
FACONS = {
    "0": _signe("HB", "HBH", haut=CHIFFRE, bon=_boucle),
    "1": _signe("BH", haut=CHIFFRE, bon=lambda a: 0.4 * _haut(a) < a[0, 1] < 0.9 * _haut(a) and a[0, 0] < a[a[:, 1].argmax(), 0] - 0.15
                and np.ptp(a[a[:, 1] < 0.25 * _haut(a), 0]) < 0.25),
    "2": _signe("H", "BH", haut=CHIFFRE, bon=lambda a: a[-1, 1] < 0.4 and a[-1, 0] > a[:, 0].min() + 0.3),
    "3": _signe("H", "BH", haut=CHIFFRE, bon=lambda a: a[-1, 0] < a[:, 0].max() - 0.2 and a[-1, 1] < 0.4),
    "4": _signe("H/H", haut=CHIFFRE),
    "5": _signe("H/", haut=CHIFFRE, bon=lambda a, b: _vers_la_droite(b) and b[:, 1].mean() > 0.75 * _haut(a)),
    "6": _signe("HB", "HBH", haut=CHIFFRE, bon=_depart_en_haut),
    "7": _signe("H/", haut=CHIFFRE, bon=lambda a, b: _vers_la_droite(b)),
    "8": _signe("HB", "BHB", haut=CHIFFRE, bon=lambda a: a[0, 1] > 0.6 * _haut(a) and _vers_la_gauche(a)),
    "9": _signe("HBH", haut=CHIFFRE),
    ".": _signe("", bon=_point),
    ",": _signe("H", bon=lambda a: _haut(a) < 0.8),
    ";": _signe("/H", bon=lambda a, b: _point(a) and _haut(b) < 0.8),
    ":": _signe("/", bon=lambda a, b: _point(a) and _point(b)),
    "!": _signe("H/", bon=lambda a, b: _point(b) and b[0, 1] < a[:, 1].min()),
    "?": _signe("H/", "BH/", bon=lambda a, b: _point(b) and b[0, 1] < a[:, 1].min() + 0.1),
    "'": _signe("H"),
    '"': _signe("H/H"),
    "-": _signe("", bon=_vers_la_droite),
    "(": _signe("H", bon=lambda a: a[:, 0].min() < min(a[0, 0], a[-1, 0]) - 0.08),
    ")": _signe("H", bon=lambda a: a[:, 0].max() > max(a[0, 0], a[-1, 0]) + 0.08),
    "€": _signe("H//", bon=lambda a, b, c: _vers_la_droite(b) and _vers_la_droite(c)),
    "°": _signe("", "HB", "HBH", bon=lambda a: len(a) > 4 and np.ptp(a, axis=0).max() < 0.8 and _vers_la_gauche(a)),
    "/": _signe("H", bon=lambda a: a[-1, 0] < a[0, 0] and np.ptp(a[:, 1]) > 0.6),
    "´": _signe("H", "", bon=lambda a: len(a) > 1 and a[-1, 1] < a[0, 1] and a[-1, 0] < a[0, 0]),
    "`": _signe("H", "", bon=lambda a: len(a) > 1 and a[-1, 1] < a[0, 1] and a[-1, 0] > a[0, 0]),
    "^": _signe("BH", "", bon=lambda a: len(a) > 2 and a[:, 1].max() > max(a[0, 1], a[-1, 1]) + 0.12),
    "¨": _signe("/", bon=lambda a, b: _point(a) and _point(b)),
}

"""Les majuscules : l'ordre des traits et la façon de tracer gardée pour chacune."""
import numpy as np

HAUTEURS = (1.15, 2.1)  # une majuscule dépasse nettement la hauteur d'un « x »


def _plat(t):
    return abs(t[-1, 0] - t[0, 0]) > abs(t[-1, 1] - t[0, 1])


def ranger(c, traits):
    """Remet les traits dans un ordre unique : beaucoup font les mêmes, dans un ordre différent."""
    if c in "THEF" and len(traits) == (2 if c == "T" else 3):
        barres = [t for t in traits if _plat(t) and np.ptp(t[:, 1]) < 0.6]
        droits = [t for t in traits if not any(t is b for b in barres)]
        if len(droits) == (2 if c == "H" else 1):
            return sorted(droits, key=lambda t: t[:, 0].mean()) + sorted(barres, key=lambda t: -t[:, 1].mean())
    if c == "X" and len(traits) == 2:  # d'abord celui qui descend vers la droite
        return sorted(traits, key=lambda t: (t[0, 0] - t[-1, 0]) * (t[0, 1] - t[-1, 1]))
    if c == "J" and len(traits) == 2:  # sans chapeau : on enlève la barre, le crochet reste un vrai geste
        barres = [_plat(t) and np.ptp(t[:, 1]) < 0.4 for t in traits]
        if sum(barres) == 1:
            return [traits[barres.index(False)]]
    return traits


def _facon(*suites, bon=lambda *t: True, hauteurs=HAUTEURS, bas=-0.45):
    """`suites` : les suites de sommets et de creux acceptées, une par trait, séparées par « / »."""
    def choisi(traits):
        from ecriture.traits import montees
        tout = np.vstack(traits)
        return bool("/".join(map(montees, traits)) in suites and hauteurs[0] < tout[:, 1].max() < hauteurs[1]
                    and tout[:, 1].min() > bas and bon(*traits))
    return choisi


def _vers_la_droite(t):
    return _plat(t) and t[-1, 0] > t[0, 0]


def _haut(t):
    return t[:, 1].max()


def _boucle(t):
    """Un rond tracé vers la gauche, à peu près fermé."""
    return t[len(t) // 4, 0] < t[len(t) * 3 // 4, 0] and np.hypot(*(t[-1] - t[0])) < 0.6


def _depart_en_haut(t):
    return t[0, 1] > 0.75 * _haut(t)


FACONS = {
    "A": _facon("HBH/", bon=lambda a, b: _vers_la_droite(b) and _depart_en_haut(a)),
    "B": _facon("HBH", bon=lambda a: _depart_en_haut(a) and a[-1, 1] < 0.4),
    "C": _facon("H", bon=lambda a: a[-1, 1] < 0.5),
    "D": _facon("HBH", bon=lambda a: _depart_en_haut(a) and a[-1, 1] < 0.4),
    "E": _facon("H//", bon=lambda a, b, c: _vers_la_droite(b) and _vers_la_droite(c) and b[:, 1].mean() > 0.75 * _haut(a)
                and 0.3 < c[:, 1].mean() / _haut(a) < 0.75 and a[-1, 0] > a[:, 0].min() + 0.25),
    "F": _facon("H//", "H/B/", bon=lambda a, b, c: _vers_la_droite(b) and _vers_la_droite(c) and b[:, 1].mean() > 0.75 * _haut(a)
                and 0.3 < c[:, 1].mean() / _haut(a) < 0.85),
    "G": _facon("HB"),
    "H": _facon("H/H/", bon=lambda a, b, c: _vers_la_droite(c)),
    "I": _facon("H", bon=lambda a: np.ptp(a[:, 0]) < 0.45 * np.ptp(a[:, 1])),
    "J": _facon("HB", "H", bon=lambda a: a[-1, 0] < a[0, 0] and _depart_en_haut(a) and a[:, 0].max() < a[0, 0] + 0.12),
    "K": _facon("HB/H", bon=lambda a, b: _depart_en_haut(a)),
    "L": _facon("H", bon=lambda a: a[-1, 0] > a[:, 0].min() + 0.3 and a[-1, 1] < 0.35),
    "M": _facon("HBHBH", bon=_depart_en_haut),
    "N": _facon("HBHB", bon=_depart_en_haut),
    "O": _facon("HB", "HBH", bon=_boucle),
    "P": _facon("HBH", bon=lambda a: _depart_en_haut(a) and a[-1, 1] > 0.25),
    "Q": _facon("HB/H", "HBH/H", bon=lambda a, b: _boucle(a) and b[-1, 0] > b[0, 0]),
    "R": _facon("HBH", bon=lambda a: _depart_en_haut(a) and a[-1, 1] < 0.35),
    "S": _facon("H", bon=lambda a: a[-1, 1] < 0.6),
    "T": _facon("H/", bon=lambda a, b: _vers_la_droite(b) and b[:, 1].mean() > 0.8 * _haut(a)),
    "U": _facon("HB", bon=lambda a: a[-1, 1] > 0.7),
    "V": _facon("HB", bon=lambda a: a[-1, 1] > 0.7),
    "W": _facon("HBHB", bon=_depart_en_haut),
    "X": _facon("H/H", bon=lambda a, b: a[-1, 0] > a[0, 0] and b[-1, 0] < b[0, 0]),
    "Y": _facon("H/H", bon=lambda a, b: a[0, 0] < b[0, 0] and a[-1, 1] > b[-1, 1] + 0.2),
    "Z": _facon("H/", bon=lambda a, b: _vers_la_droite(b)),
}

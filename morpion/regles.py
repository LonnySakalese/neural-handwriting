"""Règles du morpion à 5 : grille de 15 × 15, aligner 5 croix ou 5 ronds (en ligne, en colonne ou en diagonale).

Une grille est un tableau NumPy de 225 cases : 0 = vide, 1 = toi (croix), 2 = lui (ronds).
Une « fenêtre » est un groupe de 5 cases alignées : il y en a 572 ; toute la stratégie se lit dedans.
"""
import numpy as np

N = 15
VIDE, TOI, LUI = 0, 1, 2
CENTRE = (N // 2) * N + N // 2
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _fenetres():
    l = []
    for r in range(N):
        for c in range(N):
            for dr, dc in DIRS:
                r4, c4 = r + 4 * dr, c + 4 * dc
                if 0 <= r4 < N and 0 <= c4 < N:
                    l.append([(r + k * dr) * N + c + k * dc for k in range(5)])
    return np.array(l, dtype=np.int64)


FENETRES = _fenetres()                                  # (572, 5)
INCIDENCE = np.zeros((len(FENETRES), N * N))            # fenêtre × case : 1 si la case est dans la fenêtre
INCIDENCE[np.repeat(np.arange(len(FENETRES)), 5), FENETRES.ravel()] = 1
PAR_CASE = [np.flatnonzero(INCIDENCE[:, i]) for i in range(N * N)]


def autre(p):
    return 3 - p


def vide():
    return np.zeros(N * N, dtype=np.int8)


def cinq(b, i):
    """La fenêtre de 5 alignés passant par la case i, ou None."""
    for f in PAR_CASE[i]:
        w = FENETRES[f]
        if (b[w] == b[i]).all():
            return w
    return None


def nom_case(i):
    return "ABCDEFGHIJKLMNO"[i % N] + str(N - i // N)


def case(nom):
    return (N - int(nom[1:])) * N + "ABCDEFGHIJKLMNO".index(nom[0].upper())

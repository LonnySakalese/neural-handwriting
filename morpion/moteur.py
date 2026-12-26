"""Le moteur classique, sans réseau : c'est l'adversaire et le témoin à battre.

Même recette que la démo du site (ecriture/site/morpion.html) :
- une case vaut ce qu'elle ajoute dans les fenêtres de 5 où l'adversaire n'a rien (attaque),
  plus 0,9 fois ce qu'elle retire à l'adversaire (défense) ;
- une recherche alpha-bêta regarde `prof` coups à l'avance, sur les 12 meilleures cases à la racine
  et les 8 meilleures ensuite.
Il sait aussi lister les vraies menaces d'une grille : c'est la vérité qui servira à juger les dessins.
"""
import numpy as np

from morpion.regles import CENTRE, FENETRES, INCIDENCE, N, VIDE, autre, cinq

GAGNE = 1e7
VAL = np.array([0, 1, 12, 150, 2000, GAGNE], dtype=float)
LARGEUR_RACINE, LARGEUR = 12, 8


def comptes(b, p):
    g = b[FENETRES]
    n = (g == p).sum(1)
    return n, (g != 0).sum(1) - n


def gains(b, p):
    """Pour chaque case, ce qu'y jouer ajoute à p (une seule multiplication de matrices)."""
    n, o = comptes(b, p)
    delta = np.where(o == 0, VAL[np.minimum(n + 1, 5)] - VAL[n], 0.0)
    return INCIDENCE.T @ delta


def interet(b, p):
    return gains(b, p) + 0.9 * gains(b, autre(p))


def evaluer(b, p):
    """Note de la grille pour p, qui a le trait."""
    n, o = comptes(b, p)
    return 1.2 * VAL[n][(n > 0) & (o == 0)].sum() - VAL[o][(o > 0) & (n == 0)].sum()


def candidates(b):
    """Cases vides à 2 cases au plus d'un pion."""
    occ = (b != 0).reshape(N, N)
    if not occ.any():
        return np.array([CENTRE])
    pres = np.zeros((N + 4, N + 4), bool)
    for dr in range(5):
        for dc in range(5):
            pres[dr:dr + N, dc:dc + N] |= occ
    return np.flatnonzero(pres[2:-2, 2:-2].ravel() & ~occ.ravel())


def meilleures(b, p, k):
    c = candidates(b)
    s = interet(b, p)[c]
    return c[np.argsort(-s, kind="stable")[:k]]


class Moteur:
    def __init__(self, prof=4):
        self.prof, self.noeuds = prof, 0

    def chercher(self, b, p, d, a, be, ply):
        self.noeuds += 1
        for i in meilleures(b, p, LARGEUR):
            b[i] = p
            if cinq(b, i) is not None:
                v = GAGNE - ply
            elif d <= 1:
                v = -evaluer(b, autre(p))
            else:
                v = -self.chercher(b, autre(p), d - 1, -be, -a, ply + 1)
            b[i] = VIDE
            if v >= be:
                return v
            a = max(a, v)
        return a

    def reflechir(self, b, p):
        """Les meilleures cases de p, chacune avec sa note, de la meilleure à la moins bonne."""
        self.noeuds, b = 0, b.copy()
        if not b.any():
            return [(CENTRE, 0.0)]
        res = []
        for i in meilleures(b, p, LARGEUR_RACINE):
            b[i] = p
            if cinq(b, i) is not None:
                v = GAGNE
            elif self.prof <= 1:
                v = -evaluer(b, autre(p))
            else:
                v = -self.chercher(b, autre(p), self.prof - 1, -np.inf, np.inf, 1)
            b[i] = VIDE
            res.append((int(i), float(v)))
        return sorted(res, key=lambda x: -x[1])

    def jouer(self, b, p, rng=None, marge=0.0):
        """Le coup choisi. Avec `rng`, tire au hasard parmi les coups à moins de `marge` du meilleur (pour varier les parties)."""
        res = self.reflechir(b, p)
        if rng is None:
            return res[0][0]
        proches = [i for i, v in res if v >= res[0][1] - marge]
        return int(rng.choice(proches))


def menaces(b, p, mini=3):
    """Les fenêtres où p a au moins `mini` pions et l'adversaire aucun : la vérité des menaces de p."""
    n, o = comptes(b, p)
    return FENETRES[(n >= mini) & (o == 0)]

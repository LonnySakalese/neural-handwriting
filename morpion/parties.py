"""Le moteur joue contre lui-même : chaque position devient un exemple pour le réseau.

Un exemple = la grille vue par celui qui a le trait (ses pions, ceux de l'autre), le coup du moteur,
et le résultat final pour ce joueur (+1 gagné, 0 nul, -1 perdu).
Pour varier les parties, les premiers coups sont tirés parmi les bons coups (marge large), puis le moteur joue presque juste.

    python -m morpion.parties 400            # 400 parties → morpion/donnees/parties.npz
"""
import sys
import time
from pathlib import Path

import numpy as np

from morpion.moteur import Moteur
from morpion.regles import LUI, N, TOI, cinq, vide

DOSSIER = Path(__file__).with_name("donnees")
PROF_PROF = 2            # profondeur du moteur qui sert de professeur
DEBUT, MARGE_DEBUT, MARGE = 6, 300.0, 20.0


def vue(b, p):
    """La grille du point de vue de p : 1 = ses pions, 2 = ceux de l'autre."""
    v = np.zeros_like(b)
    v[b == p], v[(b != 0) & (b != p)] = 1, 2
    return v


def une_partie(moteur, rng):
    b, p, pos, qui = vide(), TOI, [], []
    for t in range(N * N):
        i = moteur.jouer(b, p, rng, MARGE_DEBUT if t < DEBUT else MARGE)
        pos.append((vue(b, p), i))
        qui.append(p)
        b[i] = p
        if cinq(b, i) is not None:
            return pos, [1.0 if q == p else -1.0 for q in qui]
        p = 3 - p
    return pos, [0.0] * len(qui)


def generer(parties, graine=0):
    rng, moteur = np.random.default_rng(graine), Moteur(PROF_PROF)
    grilles, coups, resultats, t0 = [], [], [], time.time()
    for k in range(parties):
        pos, res = une_partie(moteur, rng)
        grilles += [g for g, _ in pos]
        coups += [i for _, i in pos]
        resultats += res
        if (k + 1) % 20 == 0:
            print(f"{k + 1} parties, {len(coups)} positions, {time.time() - t0:.0f} s", flush=True)
    return np.array(grilles, np.int8), np.array(coups, np.int16), np.array(resultats, np.float32)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    g, c, r = generer(n)
    DOSSIER.mkdir(exist_ok=True)
    np.savez_compressed(DOSSIER / "parties.npz", grilles=g, coups=c, resultats=r)
    print(f"Écrit : {len(c)} positions de {n} parties dans {DOSSIER / 'parties.npz'}")

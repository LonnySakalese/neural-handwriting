"""Écrit un texte : le réseau trace chaque caractère, puis on les pose le long des lignes."""
import numpy as np

from ecriture.traits import en_traits

INTERLIGNE = 4.2
ESPACE, ENTRE = 1.1, 0.28     # en hauteur de « x »
REMPLACEMENTS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"', "–": "-", "—": "-",
                               "…": "...", "œ": "oe", "Œ": "Oe", "æ": "ae", "Æ": "Ae", "\t": " ",
                               "\u00a0": " ", "\u202f": " "})


def ecrire(stylo, texte, style=None, soin=0.8, largeur=40, graine=None, lettres=None):
    """Renvoie {traits, lignes, ignores} ; un trait = [[x, y], ...], y vers le bas, unité = hauteur d'un « x »."""
    texte = texte.translate(REMPLACEMENTS)
    connus = set(stylo.alphabet if lettres is None else lettres)
    ignores = sorted({c for c in texte if c not in connus and not c.isspace()})
    lignes_mots = [["".join(c for c in mot if c in connus) for mot in ligne.split()] for ligne in texte.split("\n")]
    dessins = iter(stylo.tracer("".join("".join(l) for l in lignes_mots), style, soin, graine, controle=True))
    traits, x, ligne = [], 0.0, 0
    for n, mots in enumerate(lignes_mots):
        if n:
            x, ligne = 0.0, ligne + 1
        for mot in filter(None, mots):
            lettres = [next(dessins) for _ in mot]
            gauches = [p[:, 0].min() for p, _ in lettres]
            tailles = [p[:, 0].max() - g + ENTRE for (p, _), g in zip(lettres, gauches)]
            if x and x + sum(tailles) > largeur:
                x, ligne = 0.0, ligne + 1
            for (pos, etats), g, t in zip(lettres, gauches, tailles):
                if x and x + t > largeur:  # mot plus long qu'une ligne entière
                    x, ligne = 0.0, ligne + 1
                place = pos * [1, -1] + [x - g, ligne * INTERLIGNE]
                traits += [np.round(s, 3).tolist() for s in en_traits(place, etats)]
                x += t
            x += ESPACE - ENTRE
    return {"traits": traits, "lignes": ligne + 1, "ignores": ignores}

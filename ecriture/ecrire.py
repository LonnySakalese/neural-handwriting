"""Écrit un texte : le réseau trace chaque caractère, puis on les pose le long des lignes."""
import numpy as np

from ecriture.liaisons import lier
from ecriture.signes import ACCENTS, composer, decomposer
from ecriture.traits import en_traits

INTERLIGNE = 4.2
SOIN_PAGE = 0.9  # pour écrire une page : plus appliqué que les notes (0,8), et mieux lu, 99,1 % contre 98,3 % (fiche D4)
# Mise en page : ces caractères ont leur point le plus bas sur la ligne d'écriture. Les autres (g, p, y, la virgule,
# les apostrophes, le tiret…) restent où le réseau les a mis.
POSES = set("abcdehiklmnorstuvwxzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.:!?€")
HAUTEURS = {"!": 1.5, "?": 1.5}  # une fois posés sur la ligne, ramenés à la hauteur d'une majuscule
ESPACE, ENTRE = 1.1, 0.28     # en hauteur de « x »
REMPLACEMENTS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"', "–": "-", "—": "-",
                               "…": "...", "œ": "oe", "Œ": "Oe", "æ": "ae", "Æ": "Ae", "\t": " ",
                               "\u00a0": " ", "\u202f": " "})



class Plume:
    """Réunit plusieurs réseaux : chaque caractère est tracé par celui qui l'a appris."""

    def __init__(self, stylos):
        """stylos : liste de (réseau, caractères qu'il a appris)."""
        self.stylos, self.alphabet, self.suivi = stylos, "".join(lettres for _, lettres in stylos), []

    def tracer(self, texte, style=None, soin=0.8, graine=None, controle=False, suivre=None):
        dessins, self.suivi = [None] * len(texte), []
        for k, (stylo, lettres) in enumerate(self.stylos):
            places = [i for i, c in enumerate(texte) if c in lettres]
            suivi = places.index(suivre) if suivre in places else None
            sien = style[k] if isinstance(style, list) else style   # une liste : un style par réseau (une écriture apprise)
            for i, dessin in zip(places, stylo.tracer("".join(texte[i] for i in places), sien, soin, graine, controle, suivi)):
                dessins[i] = dessin
            self.suivi += stylo.suivi
        return dessins


def poser(c, dessin, traits):
    """Pose le caractère `c` sur la ligne d'écriture : `dessin` (ses traits, sans accent) donne sa place, `traits` (avec
    accent) bouge d'un seul bloc. Un décalage, et pour ! et ? une mise à l'échelle : la forme reste celle du réseau."""
    if c not in POSES:
        return traits
    points = np.vstack(dessin)
    gauche, bas = points[:, 0].min(), points[:, 1].min()
    k = HAUTEURS[c] / max(points[:, 1].max() - bas, 1e-6) if c in HAUTEURS else 1.0
    return [(t - [gauche, bas]) * k + [gauche, 0] for t in traits]


def ecrire(stylo, texte, style=None, soin=0.8, largeur=40, graine=None, lettres=None, suivre=None, controle=True, lieur=None,
           mise_en_page=True, allure=None):
    """Renvoie {traits, lignes, ignores} ; un trait = [[x, y], ...], y vers le bas, unité = hauteur d'un « x ».

    controle : False pour voir le réseau seul, sans le contrôleur.
    `ecrites` : les caractères tracés, dans l'ordre. Avec `suivre` (le numéro de l'un d'eux), `suivi` détaille son tracé.
    `lieur` : le réseau qui attache les lettres (`liaisons.py`) ; des lettres liées forment un seul bloc.
    `mise_en_page` : pose chaque caractère sur la ligne (voir `poser`) ; False pour les garder où le réseau les a mis.
    `allure` : l'allure d'une écriture apprise sur ses phrases (geste.ajuster_allure) : {pente, ondulation, derive, liaison}.
    Appliquée autour du réseau, groupe de lettres attachées par groupe ; les formes restent les siennes.
    """
    hasard = np.random.default_rng(None if graine is None else [graine, 7])
    vague = 0.0
    texte = texte.translate(REMPLACEMENTS)
    signes = set(stylo.alphabet if lettres is None else lettres)
    connus = {c for c in texte if c not in ACCENTS and set(decomposer(c)) <= signes}
    ignores = sorted({c for c in texte if c not in connus and not c.isspace()})
    lignes_mots = [["".join(c for c in mot if c in connus) for mot in ligne.split()] for ligne in texte.split("\n")]
    ecrites = "".join(decomposer(c) for mots in lignes_mots for mot in mots for c in mot)  # é : e, puis son accent
    dessins = iter(stylo.tracer(ecrites, style, soin, graine, controle=controle, suivre=suivre))
    suivi = [{k: np.round(v, 3).tolist() if isinstance(v, (np.ndarray, np.floating)) else v for k, v in e.items()}
             for e in stylo.suivi]
    traits, x, ligne, numero = [], 0.0, 0, 0
    for n, mots in enumerate(lignes_mots):
        if n:
            x, ligne = 0.0, ligne + 1
        for mot in filter(None, mots):
            lettres = []
            for signe in map(decomposer, mot):
                morceaux = [en_traits(*next(dessins)) for _ in signe]
                lettre = composer(signe, morceaux)
                lettres.append(poser(signe[0], morceaux[0], lettre) if mise_en_page else lettre)
            if lieur:
                numero += 1
                lettres = lier(lieur, list(zip((decomposer(c)[0] for c in mot), lettres)), soin,
                               None if graine is None else [graine, numero], part=allure["liaison"] if allure else 1.0)
            if allure:   # pente : chaque groupe penche autour de sa ligne ; ondulation : il monte ou descend un peu
                penche = np.tan(np.radians(allure["pente"]))
                groupes = []
                for l in lettres:
                    vague = 0.5 * vague + np.sqrt(0.75) * allure["ondulation"] * hasard.standard_normal()
                    groupes.append([np.c_[t[:, 0] + penche * t[:, 1], t[:, 1] + vague] for t in l])
                lettres = groupes
            gauches = [np.vstack(l)[:, 0].min() for l in lettres]
            tailles = [np.vstack(l)[:, 0].max() - g + ENTRE for l, g in zip(lettres, gauches)]
            if x and x + sum(tailles) > largeur:
                x, ligne = 0.0, ligne + 1
            for lettre, g, t in zip(lettres, gauches, tailles):
                if x and x + t > largeur:  # mot plus long qu'une ligne entière
                    x, ligne = 0.0, ligne + 1
                monte = np.tan(np.radians(allure["derive"])) * x if allure else 0.0   # la ligne monte ou descend
                traits += [np.round(s * [1, -1] + [x - g, ligne * INTERLIGNE - monte], 3).tolist() for s in lettre]
                x += t
            x += ESPACE - ENTRE
    return {"traits": traits, "lignes": ligne + 1, "ignores": ignores, "ecrites": ecrites, "suivi": suivi}

"""Fait un GIF du réseau qui écrit un texte, trait après trait, sur une feuille de cahier.

    python -m ecriture.animer "neural-handwriting" docs/images/neural-handwriting.gif

Options : --graine N (un autre tirage), --controle (avec le contrôleur ; par défaut, le réseau seul),
--detache (lettres non attachées), --largeur 900 (en pixels).
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

from ecriture.ecrire import INTERLIGNE, SOIN_PAGE, ecrire
from ecriture.groupes import PERSONNE
from ecriture.serveur import dernier_groupe, dernieres_liaisons

PAPIER, LIGNE, LIGNE_PALE, MARGE, ENCRE = (253, 252, 247), (214, 224, 238), (238, 242, 248), (238, 190, 190), (29, 43, 107)
ECHELLE = 3  # on dessine 3 fois plus grand, puis on réduit : traits lisses


def animer(page, largeur=900, images=70, fin=1800, epaisseur=2.6):
    """Liste d'images PIL : le texte apparaît point par point, puis reste affiché `fin` ms."""
    traits = [np.array(t, float) for t in page["traits"] if len(t)]
    tout = np.vstack(traits)
    (x0, y0), (x1, y1) = tout.min(0), tout.max(0)
    unite = (largeur * 0.82) / (x1 - x0)                       # pixels par hauteur de « x »
    hauteur = int((y1 - y0) * unite + 2.2 * unite)
    gauche, haut = largeur * 0.11 - x0 * unite, 1.1 * unite - y0 * unite
    E = ECHELLE

    fond = Image.new("RGB", (largeur * E, hauteur * E), PAPIER)
    d = ImageDraw.Draw(fond)
    for k in range(page["lignes"]):                            # lignes du cahier : ligne d'écriture et hauteur d'un « x »
        y = (haut + k * INTERLIGNE * unite) * E
        d.line([(0, y), (largeur * E, y)], fill=LIGNE, width=E)
        d.line([(0, y - unite * E), (largeur * E, y - unite * E)], fill=LIGNE_PALE, width=E)
    d.line([(largeur * 0.07 * E, 0), (largeur * 0.07 * E, hauteur * E)], fill=MARGE, width=E)

    points = [[(gauche + x * unite) * E, (haut + y * unite) * E] for t in traits for x, y in t]
    debuts = np.cumsum([0] + [len(t) for t in traits])
    total, sorties = len(points), []
    for i in range(1, images + 1):
        n = round(total * i / images)
        im = fond.copy()
        d = ImageDraw.Draw(im)
        for a, b in zip(debuts[:-1], debuts[1:]):
            morceau = [tuple(p) for p in points[a:min(b, n)]]
            if len(morceau) == 1:
                x, y = morceau[0]
                r = epaisseur * E / 2
                d.ellipse([x - r, y - r, x + r, y + r], fill=ENCRE)
            elif morceau:
                d.line(morceau, fill=ENCRE, width=round(epaisseur * E), joint="curve")
                for x, y in (morceau[0], morceau[-1]):            # bouts arrondis
                    r = epaisseur * E / 2
                    d.ellipse([x - r, y - r, x + r, y + r], fill=ENCRE)
        sorties.append(im.resize((largeur, hauteur), Image.LANCZOS))
    return sorties


def main():
    p = argparse.ArgumentParser(description="GIF du réseau qui écrit un texte.")
    p.add_argument("texte")
    p.add_argument("sortie")
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--controle", action="store_true", help="avec le contrôleur (par défaut : le réseau seul)")
    p.add_argument("--detache", action="store_true", help="lettres non attachées")
    p.add_argument("--largeur", type=int, default=900)
    a = p.parse_args()
    _, plume, lettres, _ = dernier_groupe()
    lieur = None if a.detache else dernieres_liaisons()[1]
    page = ecrire(plume, a.texte, style=PERSONNE, soin=SOIN_PAGE, largeur=200, graine=a.graine, lettres=lettres,
                  controle=a.controle, lieur=lieur)
    images = animer(page, a.largeur)
    durees = [35] * (len(images) - 1) + [1800]
    images[0].save(a.sortie, save_all=True, append_images=images[1:], duration=durees, loop=0, optimize=True)
    print(f"{a.sortie} : {len(images)} images" + (f" ; ignorés : {''.join(page['ignores'])}" if page["ignores"] else ""))


if __name__ == "__main__":
    main()

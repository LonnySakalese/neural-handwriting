"""Les vrais mots attachés : BRUSH (BRown University Stylus Handwriting), 170 personnes au stylet.

A. Kotani, S. Tellex et J. Tompkin, ECCV 2020. https://github.com/brownvc/decoupled-style-descriptors
Usage non commercial seulement, y compris pour tout réseau entraîné avec ces gestes.

Chaque point porte le numéro de sa lettre : on sait donc où une lettre finit, et si le stylo s'est levé avant la suivante.
"""
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

from ecriture.traits import MAX_POINTS, SANS_JAMBE, en_sequence

DOSSIER = Path(__file__).with_name("brush")
ARCHIVE, CACHE = DOSSIER / "brush.zip", DOSSIER / "brush.npz"
PERMIS = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
          ("numpy.core.multiarray", "scalar"), ("_codecs", "encode")}


class LecteurSur(pickle.Unpickler):
    """Un pickle peut exécuter du code à l'ouverture : on n'accepte que des tableaux de nombres et du texte."""

    def find_class(self, module, nom):
        if (module, nom) not in PERMIS:
            raise pickle.UnpicklingError(f"refusé : {module}.{nom}")
        return super().find_class(module.replace("numpy.core", "numpy._core"), nom)


def lire():
    """[(texte, personne, points)] ; un point = (x, y vers le bas, le stylo se lève, numéro de la lettre)."""
    if not CACHE.exists():
        if not ARCHIVE.exists():
            raise FileNotFoundError(f"{ARCHIVE} manque : voir ecriture/README.md")
        points, debuts, textes, qui = [], [0], [], []
        with zipfile.ZipFile(ARCHIVE) as z:
            for nom in z.namelist():
                morceaux = nom.split("/")
                if len(morceaux) != 3 or not (morceaux[1].isdigit() and morceaux[2].isdigit()):
                    continue  # versions rééchantillonnées et fichiers du système
                texte, dessin, lettre = LecteurSur(io.BytesIO(z.read(nom))).load()
                points.append(np.c_[dessin, np.where(lettre.max(1) > 0, lettre.argmax(1), -1)].astype(np.float32))
                debuts.append(debuts[-1] + len(dessin))
                textes.append(texte)
                qui.append(int(morceaux[1]))
        np.savez(CACHE, points=np.vstack(points), debut=debuts, texte=np.array(textes), qui=qui)
    with np.load(CACHE, allow_pickle=False) as d:
        points, debuts = d["points"], d["debut"]
        return [(str(t), int(q), points[a:b]) for t, q, a, b in zip(d["texte"], d["qui"], debuts[:-1], debuts[1:])]


def redresser(dessins):
    """Même repère que `traits` : la ligne à y = 0, le haut d'un « x » à y = 1, y monte."""
    corps = [[(p[p[:, 3] == k, 1].max(), p[p[:, 3] == k, 1].min()) for k, c in enumerate(t)
              if c in SANS_JAMBE and (p[:, 3] == k).sum() > 3] for t, _, p in dessins]
    tailles, resultat = {}, []
    for (_, qui, _), c in zip(dessins, corps):
        tailles.setdefault(qui, []).extend(bas - haut for bas, haut in c)
    tailles = {q: np.median(v) for q, v in tailles.items() if v}
    for (texte, qui, p), c in zip(dessins, corps):
        if len(c) >= 2 and tailles[qui] > 0:
            ligne = np.median([bas for bas, _ in c])
            xy = np.c_[p[:, 0], ligne - p[:, 1]] / tailles[qui]
            resultat.append((texte, qui, xy, p[:, 2] > 0, p[:, 3].astype(int)))
    return resultat


def lettres_attachees(redresses, lettres, au_plus=150, graine=0):
    """De vraies lettres prises dans des mots attachés, au format de `traits.charger`, pour former le lecteur.

    Une lettre est retenue si le stylo ne s'est pas levé avant ou après elle.
    """
    trouvees = {c: [] for c in lettres}
    for n, (texte, qui, xy, leve, lettre) in enumerate(redresses):
        lie = np.flatnonzero((lettre[1:] != lettre[:-1]) & ~leve[:-1])
        for k in {*lettre[lie], *lettre[lie + 1]} - {-1}:
            ici = np.flatnonzero(lettre == k)
            if texte[k] in trouvees and len(ici) > 5:
                coupes = np.flatnonzero(leve[ici[:-1]] | (np.diff(ici) > 1)) + 1
                pos, etats = en_sequence(np.split(xy[ici], coupes))
                if len(pos) <= MAX_POINTS:
                    trouvees[texte[k]].append((texte[k], 1000 + qui, n, pos, etats))
    r = np.random.default_rng(graine)
    return [v[i] for v in trouvees.values() for i in r.permutation(len(v))[:au_plus]]

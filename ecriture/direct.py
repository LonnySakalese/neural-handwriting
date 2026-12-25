"""Ce que fait l'entraînement, en direct : groupes.py l'écrit dans modeles/essais/direct.json, la page Entraînement le lit.

Le fichier est réécrit en entier à chaque fois (d'abord dans un fichier temporaire), pour que la page ne lise
jamais un fichier à moitié écrit.
"""
import atexit
import json
import os
import time
from pathlib import Path

import numpy as np

from ecriture.traits import en_traits

FICHIER = Path(__file__).with_name("modeles") / "essais" / "direct.json"


class Direct:
    def __init__(self, groupe, lettres, nouvelles, tours_max, lots_par_tour, lot, commande, fichier=FICHIER, affiner=None):
        self.fichier, self.debut = Path(fichier), time.time()
        self.e = {"etat": "preparation", "groupe": groupe, "lettres": lettres, "nouvelles": nouvelles, "commande": commande,
                  "tours_max": tours_max, "lots_par_tour": lots_par_tour, "lot_taille": lot, "debut": self.debut,
                  "tour": 0, "lot": 0, "phase": None, "pas": None, "perte_lot": None, "besoin": {},
                  "historique": [], "traces": {}, "journal": [], "examen": None, "affiner": affiner}
        self.noter("Préparation : chargement des exemples et des deux juges.")
        atexit.register(self._sortie)

    def _sortie(self):  # Ctrl+C, erreur : la page doit savoir que plus rien ne tourne
        if self.e["etat"] not in ("valide", "echec"):
            self.finir("arrete", "L'entraînement s'est arrêté avant la fin.")

    def _ecrire(self):
        self.e["maj"], self.e["duree"] = time.time(), time.time() - self.debut
        self.fichier.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.fichier.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.e, ensure_ascii=False, separators=(",", ":")), "utf-8")
        # Sous Windows, remplacer un fichier que la page est en train de lire est refusé : on réessaie,
        # puis on abandonne cette mise à jour. L'affichage ne doit jamais arrêter l'entraînement.
        for essai in range(5):
            try:
                os.replace(tmp, self.fichier)
                return
            except PermissionError:
                time.sleep(0.05 * (essai + 1))

    def noter(self, texte):
        self.e["journal"] = (self.e["journal"] + [{"t": time.time() - self.debut, "texte": texte}])[-60:]
        self._ecrire()

    def nouveau_tour(self, tour, phase, pas, besoin):
        self.e.update(etat="apprentissage", tour=tour, lot=0, phase=phase, pas=pas, besoin={c: float(v) for c, v in besoin.items()})
        self._ecrire()

    def lot(self, numero, perte):
        self.e.update(lot=numero, perte_lot=float(perte))
        if numero % 10 == 0 or numero == self.e["lots_par_tour"]:
            self._ecrire()

    def test(self, quoi):
        self.e["etat"] = quoi
        self._ecrire()

    def fin_tour(self, tour, perte, seul, controle, stylo):
        """Note le tour, et fait tracer chaque lettre une fois au réseau seul, pour montrer où il en est."""
        texte = self.e["lettres"]
        dessins = stylo.tracer(texte, 1, 0.8, graine=tour, controle=False)
        self.e["traces"] = {c: [np.round(t, 3).tolist() for t in en_traits(*d)] for c, d in zip(texte, dessins)}
        self.e["historique"].append({"tour": tour, "perte": float(perte), "seul": {c: float(v) for c, v in seul.items()},
                                     "controle": {c: float(v) for c, v in controle.items()}, "t": time.time() - self.debut})
        moyenne = np.mean(list(seul.values()))
        faibles = [c for c, v in sorted(seul.items(), key=lambda x: x[1]) if v <= 0.95]
        self.noter(f"Tour {tour} : erreur {perte:.3f}, réseau seul {moyenne:.1%}"
                   + (f", sous 95 % : {' '.join(faibles)}" if faibles else ", toutes les lettres au-dessus de 95 %."))

    def examen(self, seul, controle):
        self.e["examen"] = {"seul": {c: float(v) for c, v in seul.items()}, "controle": {c: float(v) for c, v in controle.items()}}
        self._ecrire()

    def finir(self, etat, texte):
        self.e["etat"] = etat
        self.noter(texte)


class Muet:
    """Quand plusieurs entraînements tournent à la fois : personne n'écrit le fichier."""
    def __getattr__(self, _):
        return lambda *a, **k: None

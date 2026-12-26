"""Étape 1 : le réseau témoin, sans dessin. Il apprend en imitant le moteur, puis on le fait jouer contre lui.

    python -m morpion.apprendre 30          # 30 passages sur les parties → morpion/modeles/temoin.npz
    python -m morpion.apprendre --match     # le témoin enregistré contre le moteur, profondeurs 2 et 3

La note qui compte est le match : victoires du réseau contre le moteur, en alternant qui commence.
L'accord avec le professeur (même coup que le moteur sur des positions jamais vues) n'est qu'un indice.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from morpion.moteur import Moteur
from morpion.parties import DOSSIER, vue
from morpion.regles import CENTRE, LUI, N, TOI, cinq, vide
from morpion.reseau import Adam, Joueur, symetrie

MODELES = Path(__file__).with_name("modeles")
LOT, PAS = 64, 1e-3
FICHIER_DIRECT = MODELES / "direct.json"


class Suivi:
    """Écrit l'état de l'entraînement dans direct.json : la page « Entraînement morpion » le lit toutes les 3 s."""

    def __init__(self, passages, apprendre, examen, fichier=None):
        self.debut, self.fichier = time.time(), fichier or FICHIER_DIRECT
        self.e = {"etat": "apprentissage", "debut": self.debut, "passages": passages, "passage": 0, "avance": 0.0,
                  "positions": {"apprendre": apprendre, "examen": examen}, "historique": [], "partie": None, "matchs": {}}

    def maj(self, **champs):
        self.e.update(champs)
        self.e["maj"] = time.time()
        MODELES.mkdir(exist_ok=True)
        tmp = self.fichier.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.e, ensure_ascii=False, separators=(",", ":")), "utf-8")
        for essai in range(5):  # sous Windows, la page peut être en train de lire le fichier : on réessaie
            try:
                os.replace(tmp, self.fichier)
                return
            except PermissionError:
                time.sleep(0.05 * (essai + 1))


def charger_parties():
    d = np.load(DOSSIER / "parties.npz")
    g, c, r = d["grilles"], d["coups"].astype(np.int64), d["resultats"]
    coupe = int(len(c) * 0.9)  # les 10 % de la fin (des parties entières ou presque) servent d'examen
    return (g[:coupe], c[:coupe], r[:coupe]), (g[coupe:], c[coupe:], r[coupe:])


def examiner(j, g, c, r):
    lp, lv, _, prob = j.perte(g, c, r)
    return lp, lv, float((prob.argmax(1) == c).mean())


CENTRE_5x5 = [CENTRE + dr * N + dc for dr in range(-2, 3) for dc in range(-2, 3)]


def une_partie(j, moteur, reseau_commence, rng):
    """(coups joués dans l'ordre, issue pour le réseau). Le premier coup est tiré dans le carré 5 × 5 du centre."""
    b, p, coups = vide(), TOI, []
    i = int(rng.choice(CENTRE_5x5))
    for _ in range(N * N):
        b[i] = p
        coups.append(i)
        tour_reseau = (p == TOI) == reseau_commence
        if cinq(b, i) is not None:
            return coups, "gagnees" if tour_reseau else "perdues"
        p = 3 - p
        if (b != 0).all():
            break
        tour_reseau = (p == TOI) == reseau_commence
        i = j.choisir(vue(b, p))[0] if tour_reseau else moteur.jouer(b, p, rng)
    return coups, "nulles"


def match(j, prof, parties=20, graine=0):
    """Le réseau contre le moteur, en alternant qui commence."""
    rng, moteur, bilan = np.random.default_rng(graine), Moteur(prof), {"gagnees": 0, "nulles": 0, "perdues": 0}
    for k in range(parties):
        bilan[une_partie(j, moteur, k % 2 == 0, rng)[1]] += 1
    return bilan


def entrainer(passages, graine=0):
    (g, c, r), examen = charger_parties()
    print(f"{len(c)} positions pour apprendre, {len(examen[1])} pour l'examen", flush=True)
    rng, j = np.random.default_rng(graine), Joueur(graine=graine)
    opt, meilleur = Adam(j.p, PAS), -1.0
    MODELES.mkdir(exist_ok=True)
    suivi, moteur_demo = Suivi(passages, len(c), len(examen[1])), Moteur(2)
    suivi.maj()
    for e in range(passages):
        t0, ordre, pertes = time.time(), rng.permutation(len(c)), []
        for k in range(0, len(ordre) - LOT + 1, LOT):
            if k % (LOT * 40) == 0:
                suivi.maj(passage=e, avance=k / len(ordre))
            idx = ordre[k:k + LOT]
            gs, cs = symetrie(g[idx], c[idx], int(rng.integers(8)))
            lp, lv, grads, _ = j.perte(gs, cs, r[idx])
            opt.etape(j.p, grads)
            pertes.append((lp, lv))
        lp, lv, accord = examiner(j, *examen)
        a, b = np.mean(pertes, 0)
        print(f"passage {e + 1:2d} : perte coup {a:.3f} / résultat {b:.3f} | examen : coup {lp:.3f}, résultat {lv:.3f}, "
              f"même coup que le moteur {accord:.1%} | {time.time() - t0:.0f} s", flush=True)
        if accord > meilleur:
            meilleur = accord
            j.sauver(MODELES / "temoin.npz")
        coups, issue = une_partie(j, moteur_demo, e % 2 == 0, rng)  # une partie témoin contre le moteur, pour la page
        suivi.e["historique"].append({"passage": e + 1, "perte_coup": float(a), "perte_resultat": float(b), "examen_coup": float(lp),
                                      "examen_resultat": float(lv), "accord": accord, "duree": time.time() - t0})
        suivi.maj(passage=e + 1, avance=0.0, partie={"passage": e + 1, "coups": coups, "issue": issue,
                                                     "reseau_commence": e % 2 == 0, "joueurs": "réseau contre moteur (profondeur 2)"})
    suivi.maj(etat="match")
    for prof in (2, 3):
        suivi.e["matchs"][str(prof)] = match(Joueur.charger(MODELES / "temoin.npz"), prof, 20, graine=prof)
        print(f"Match contre le moteur, profondeur {prof} :", suivi.e["matchs"][str(prof)], flush=True)
        suivi.maj()
    suivi.maj(etat="fini")
    return Joueur.charger(MODELES / "temoin.npz")


if __name__ == "__main__":
    if "--match" in sys.argv:
        j = Joueur.charger(MODELES / "temoin.npz")
        for prof in (2, 3):
            print(f"Match contre le moteur, profondeur {prof} :", match(j, prof, 20, graine=prof), flush=True)
    else:
        entrainer(int(sys.argv[1]) if len(sys.argv) > 1 else 30)

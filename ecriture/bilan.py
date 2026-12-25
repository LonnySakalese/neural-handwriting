"""Le bilan du réseau seul, pour la page des notes neuronales : python -m ecriture.bilan

Pour chaque caractère appris, le réseau trace 100 fois sans contrôleur. Les deux juges notent chaque tracé,
et chaque raté reçoit sa cause probable, tirée du plan de la lettre. On garde quelques tracés pour les montrer.
Écrit modeles/bilan.json. Long : les juges sont préparés pour chaque groupe.
"""
import json
import os
from collections import Counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np

from ecriture.groupes import DOSSIER, MAJUSCULES, PERSONNE, SOIN, preparer
from ecriture.plan import _accroche_bonne, formes, juger
from ecriture.reseau import Stylo
from ecriture.traits import MAX_POINTS, en_traits

FOIS, GARDES, RATES_GARDES = 100, 18, 12
FICHIER = DOSSIER / "bilan.json"


def cause(stylo, c, pos, etats):
    """Pourquoi ce tracé s'écarte du plan de la lettre, ou None s'il le respecte."""
    plan = stylo.plans.get(c)
    if plan is None:
        return None
    if len(pos) >= MAX_POINTS:
        return "ne s'arrête pas"
    traits = en_traits(pos, etats)
    attendus = sorted({len(m["signature"]) for m in plan["modeles"]})
    if attendus and len(traits) not in attendus:
        if len(traits) < min(attendus):
            return "oublie de lever le stylo" if len(traits) == 1 else "trait manquant"
        return "trait en trop"
    if "accroche" in plan and not _accroche_bonne(plan["accroche"], traits):
        return "trait suivant mal placé"
    avancement = sum(np.hypot(*np.diff(t, axis=0).T).sum() for t in traits) / plan["longueur"]
    if avancement < plan["min"]:
        return "s'arrête trop tôt"
    if avancement > plan["max"]:
        return "tracé trop long"
    avis = juger(stylo.plans, c, pos, etats, avancement, True)
    if avis == "lettre":
        return "ressemble à un autre caractère"
    if avis == "etape":
        return "forme d'une étape"
    return None


def bilan_groupe(numero, lettres_du_groupe):
    _, juges = preparer(numero)
    stylo = Stylo.charger(DOSSIER / f"groupe_{numero}.npz")
    resultat = {}
    for c in lettres_du_groupe:
        dessins = stylo.tracer(c * FOIS, PERSONNE, SOIN, graine=11, controle=False)
        lu = juges[0].lire(dessins), juges[1].lire(dessins)
        fiches = []
        for k, (pos, etats) in enumerate(dessins):
            juste = lu[0][k] == c or lu[1][k] == c
            fiches.append({"juste": bool(juste), "lu": lu[0][k] if lu[0][k] != c else lu[1][k],
                           "cause": None if juste else (cause(stylo, c, pos, etats) or "refusé par les juges"),
                           "traits": [np.round(t, 3).tolist() for t in en_traits(pos, etats)]})
        rates = [f for f in fiches if not f["juste"]]
        gardes = rates[:RATES_GARDES]
        gardes += [f for f in fiches if f["juste"]][:GARDES - len(gardes)]
        resultat[c] = {"reussite": 1 - len(rates) / FOIS, "causes": Counter(f["cause"] for f in rates).most_common(),
                       "trace": gardes}
        print(f"{c} : {1 - len(rates) / FOIS:.0%}", flush=True)
    return resultat


if __name__ == "__main__":
    numeros = sorted(int(f.stem[7:]) for f in DOSSIER.glob("groupe_*.npz"))
    minuscules = [n for n in numeros if n < MAJUSCULES]
    tout = {}
    for n in ([max(minuscules)] if minuscules else []) + [n for n in numeros if n >= MAJUSCULES]:
        lettres = json.loads((DOSSIER / f"groupe_{n}.json").read_text("utf-8"))["lettres"]
        tout.update(bilan_groupe(n, lettres))
    FICHIER.write_text(json.dumps({"fois": FOIS, "caracteres": tout}, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(f"Écrit : {FICHIER}", flush=True)

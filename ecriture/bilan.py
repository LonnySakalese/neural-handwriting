"""Le bilan du réseau seul, pour la page des notes neuronales : python -m ecriture.bilan

`python -m ecriture.bilan groupe_7_moments_10_tour_16` fait le bilan d'un essai (modeles/essais/<essai>.npz),
écrit dans modeles/essais/bilans/, pour le comparer au réseau validé sur la page. Mêmes hasards : le tracé n°7
de l'essai et celui du réseau validé partent des mêmes tirages.

Pour chaque caractère appris, le réseau trace 100 fois sans contrôleur. Les deux juges notent chaque tracé,
et chaque raté reçoit sa cause probable, tirée du plan de la lettre. On garde quelques tracés pour les montrer,
chacun avec son numéro parmi les 100 (n) : le même numéro désigne toujours le même tracé (hasard fixé).
Écrit modeles/bilan.json. Long : les juges sont préparés pour chaque groupe.
"""
import json
import os
import re
import sys
from collections import Counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np

from ecriture.groupes import DOSSIER, ESSAIS, MAJUSCULES, PERSONNE, SOIN, preparer
from ecriture.lecteur import reconnu
from ecriture.plan import _accroche_bonne, formes, juger
from ecriture.reseau import Stylo
from ecriture.traits import MAX_POINTS, en_traits

FOIS, GARDES, RATES_GARDES = 100, 16, 16
FICHIER = DOSSIER / "bilan.json"
BILANS_ESSAIS = ESSAIS / "bilans"
NOM_ESSAI = re.compile(r"groupe_(\d+)[A-Za-z0-9_]*")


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


def bilan_groupe(numero, lettres_du_groupe, chemin=None):
    _, juges = preparer(numero)
    stylo = Stylo.charger(chemin or DOSSIER / f"groupe_{numero}.npz")
    resultat = {}
    for c in lettres_du_groupe:
        dessins = stylo.tracer(c * FOIS, PERSONNE, SOIN, graine=11, controle=False)
        lu = juges[0].lire(dessins), juges[1].lire(dessins)
        fiches = []
        for k, (pos, etats) in enumerate(dessins):
            juste = reconnu(c, lu[0][k]) or reconnu(c, lu[1][k])
            fiches.append({"n": k + 1, "juste": bool(juste), "lu": lu[0][k] if lu[0][k] != c else lu[1][k],
                           "cause": None if juste else (cause(stylo, c, pos, etats) or "refusé par les juges"),
                           "traits": [np.round(t, 3).tolist() for t in en_traits(pos, etats)]})
        rates = [f for f in fiches if not f["juste"]]
        # Les premiers tracés dans l'ordre : un échantillon fidèle. Et les ratés à part, pour les étudier.
        resultat[c] = {"reussite": 1 - len(rates) / FOIS, "causes": Counter(f["cause"] for f in rates).most_common(),
                       "trace": fiches[:GARDES], "rates": rates[:RATES_GARDES]}
        print(f"{c} : {1 - len(rates) / FOIS:.0%}", flush=True)
    return resultat


def bilan_essai(essai):
    m = NOM_ESSAI.fullmatch(essai)
    chemin = ESSAIS / f"{essai}.npz"
    if not m or not chemin.exists():
        sys.exit(f"Essai introuvable : {chemin}")
    numero = int(m.group(1))
    lettres = json.loads((DOSSIER / f"groupe_{numero}.json").read_text("utf-8"))["lettres"]
    BILANS_ESSAIS.mkdir(parents=True, exist_ok=True)
    sortie = BILANS_ESSAIS / f"{essai}.json"
    sortie.write_text(json.dumps({"fois": FOIS, "reseau": essai, "groupe": numero, "caracteres": bilan_groupe(numero, lettres, chemin)},
                                 ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(f"Écrit : {sortie}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        bilan_essai(sys.argv[1])
        sys.exit()
    numeros = sorted(int(f.stem[7:]) for f in DOSSIER.glob("groupe_*.npz"))
    minuscules = [n for n in numeros if n < MAJUSCULES]
    tout = {}
    for n in ([max(minuscules)] if minuscules else []) + [n for n in numeros if n >= MAJUSCULES]:
        lettres = json.loads((DOSSIER / f"groupe_{n}.json").read_text("utf-8"))["lettres"]
        tout.update(bilan_groupe(n, lettres))
    FICHIER.write_text(json.dumps({"fois": FOIS, "caracteres": tout}, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(f"Écrit : {FICHIER}", flush=True)

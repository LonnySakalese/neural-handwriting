"""La note des vraies personnes, avec les mêmes juges que le réseau : python -m ecriture.humains

Pour chaque caractère appris, on prend toutes les vraies écritures (UJI : 60 personnes, deux essais).
Chacune est notée par des juges qui n'ont jamais vu cette personne : le lecteur est appris sur les deux autres
tiers des personnes, le juge du geste ne compare qu'aux autres personnes. Même règle que pour le réseau :
un caractère n'est raté que si les deux juges le refusent.

On peut alors comparer : le réseau seul fait-il aussi bien que de vrais humains ?
Écrit modeles/humains.json. Long : les juges sont préparés pour chaque groupe, comme dans bilan.py.
"""
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from ecriture.groupes import DOSSIER, MAJUSCULES, preparer
from ecriture.lecteur import reconnu
from ecriture.traits import charger

FICHIER = DOSSIER / "humains.json"


def note_humaine(numero, lettres, exemples):
    """{caractère: {"reussite", "n", "lecteur", "geste"}} pour les vraies personnes."""
    _, (lecteur, geste) = preparer(numero)
    resultat = {}
    for c in lettres:
        vrais = [e for e in exemples if e[0] == c]
        lus = [(lecteur.croise.get((c, e[1], e[2])), geste.lire_sans(e[3], e[1])) for e in vrais]
        par_lecteur = [reconnu(c, a) for a, _ in lus if a is not None]
        par_geste = [reconnu(c, b) for _, b in lus]
        justes = [reconnu(c, a) or reconnu(c, b) for a, b in lus]
        resultat[c] = {"reussite": sum(justes) / len(justes), "n": len(justes),
                       "lecteur": sum(par_lecteur) / max(1, len(par_lecteur)), "geste": sum(par_geste) / len(par_geste)}
        print(f"{c} : {resultat[c]['reussite']:.1%} sur {len(justes)} vraies écritures", flush=True)
    return resultat


if __name__ == "__main__":
    numeros = sorted(int(f.stem[7:]) for f in DOSSIER.glob("groupe_*.npz"))
    minuscules = [n for n in numeros if n < MAJUSCULES]
    exemples = charger()[1]
    tout = {}
    for n in ([max(minuscules)] if minuscules else []) + [n for n in numeros if n >= MAJUSCULES]:
        lettres = json.loads((DOSSIER / f"groupe_{n}.json").read_text("utf-8"))["lettres"]
        tout.update(note_humaine(n, lettres, exemples))
    FICHIER.write_text(json.dumps({"caracteres": tout}, ensure_ascii=False, separators=(",", ":")), "utf-8")
    moyenne = sum(v["reussite"] for v in tout.values()) / len(tout)
    print(f"Moyenne des vraies personnes : {moyenne:.1%} sur {len(tout)} caractères. Écrit : {FICHIER}", flush=True)
    sys.exit()

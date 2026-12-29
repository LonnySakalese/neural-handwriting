"""Le test honnête : le réseau de phrases écrit-il comme une personne qu'il n'a jamais vue ?

Pour chaque personne de numéro impair de BRUSH (aucune n'a servi à l'entraînement) :
  - son empreinte s'apprend sur 5 de ses phrases, réseau figé ;
  - le réseau écrit 5 autres de ses phrases, qu'il n'a pas vues ;
  - on mesure les 7 mesures de forme de geste.py sur ses vraies phrases et sur celles du réseau.

Sa marge naturelle, pour une mesure : l'écart médian entre deux de ses vraies phrases (deux textes différents).
Le réseau est « dans sa marge » si l'écart médian entre une phrase du réseau et une de ses vraies phrases (là aussi
deux textes différents) ne dépasse pas cette marge : le réseau passe pour une phrase de plus de cette personne.

Comparé à trois autres façons d'écrire ses phrases :
  - moyenne  : le même réseau avec l'empreinte de la personne moyenne (il n'a rien lu de cette personne) ;
  - hasard   : l'empreinte d'une personne d'entraînement au hasard ;
  - humain   : les vraies phrases d'une autre personne jamais vue (un autre être humain) ;
  - soi      : 5 autres vraies phrases de la même personne : le plafond, ce qu'aurait une copie parfaite.
               (Avec des médianes, une copie parfaite n'est dans la marge qu'environ une fois sur deux.)

    python -m ecriture.inconnus          # toutes les personnes de test (environ une heure)
    python -m ecriture.inconnus 10       # les 10 premières seulement
"""
import json
import sys

import numpy as np
import torch

from ecriture.geste import FORME, mesurer
from ecriture.phrases import (DOSSIER, apprendre_style, charger, charger_modele, ecrire, empreinte_moyenne,
                              traits_de, vraisemblance)

RESULTATS = DOSSIER / "modeles" / "inconnus.json"
VUES, ECRITES, TEMOINS = 5, 5, 5   # phrases pour lire le style, phrases à écrire, autres vraies phrases (plafond)
SOIN = 0.5               # un peu de soin, comme une personne qui s'applique un peu ; le même pour toutes les façons


def phrases_utilisables(modele, phrases):
    """Des phrases faites surtout de lettres, d'au moins deux mots, que le réseau sait écrire."""
    bonnes = []
    for t, q, p, k in phrases:
        signes = [c for c in t if not c.isspace()]
        if (" " in t.strip() and len(signes) >= 10 and all(c in modele.index for c in signes)
                and sum(c.isalpha() for c in signes) >= 0.8 * len(signes)):
            bonnes.append((t, q, p, k))
    return bonnes


def ecart(a, b):
    """Pour chaque mesure : écart médian sur toutes les paires (a[i], b[j]) de textes différents (i != j)."""
    r = {}
    for m in FORME:
        v = [abs(x[m] - y[m]) for i, x in enumerate(a) for j, y in enumerate(b)
             if i != j and x[m] is not None and y[m] is not None]
        r[m] = float(np.median(v)) if v else None
    return r


def tester(nombre=None, suivi=print):
    torch.set_num_threads(4)
    modele, sauve = charger_modele()
    toutes = phrases_utilisables(modele, charger(1))        # personnes de numéro impair : jamais vues
    par = {}
    for ph in toutes:
        par.setdefault(ph[1], []).append(ph)
    qui = [q for q in sorted(par) if len(par[q]) >= VUES + ECRITES + TEMOINS][:nombre]
    r = np.random.default_rng(0)
    choix = {q: [par[q][i] for i in r.permutation(len(par[q]))[:VUES + ECRITES + TEMOINS]] for q in qui}
    moyenne = empreinte_moyenne(modele)
    res = []
    for n, q in enumerate(qui):
        vues, ecrites, temoins = choix[q][:VUES], choix[q][VUES:VUES + ECRITES], choix[q][VUES + ECRITES:]
        e = apprendre_style(modele, [(t, p, k) for t, _, p, k in vues])
        hasard = modele.style.weight[r.integers(len(modele.personnes))].detach()
        autre = qui[(n + 1) % len(qui)]                     # une autre personne de test, ses vraies phrases
        vraies = [mesurer(traits_de(p), t) for t, _, p, _ in ecrites]
        facons = {
            "reseau": [mesurer(ecrire(modele, t, e, SOIN, graine=i), t) for i, (t, _, _, _) in enumerate(ecrites)],
            "moyenne": [mesurer(ecrire(modele, t, moyenne, SOIN, graine=i), t) for i, (t, _, _, _) in enumerate(ecrites)],
            "hasard": [mesurer(ecrire(modele, t, hasard, SOIN, graine=i), t) for i, (t, _, _, _) in enumerate(ecrites)],
            "humain": [mesurer(traits_de(p), t) for t, _, p, _ in choix[autre][VUES:VUES + ECRITES]],
            "soi": [mesurer(traits_de(p), t) for t, _, p, _ in temoins],
        }
        cachees = [(t, p, k) for t, _, p, k in ecrites]
        ligne = {"personne": q, "textes": [t for t, _, _, _ in ecrites],
                 "marge": ecart(vraies, vraies),
                 "ecarts": {f: ecart(v, vraies) for f, v in facons.items()},
                 "vraisemblance": {"reseau": vraisemblance(modele, cachees, e),
                                   "moyenne": vraisemblance(modele, cachees, moyenne)}}
        ligne["dans_la_marge"] = {f: sum(1 for m in FORME if ligne["marge"][m] is not None and d[m] is not None
                                         and d[m] <= ligne["marge"][m]) for f, d in ligne["ecarts"].items()}
        res.append(ligne)
        suivi(f"personne {q} ({n + 1}/{len(qui)}) : dans la marge "
              + ", ".join(f"{f} {v}/{len(FORME)}" for f, v in ligne["dans_la_marge"].items())
              + f" ; vraisemblance réseau {ligne['vraisemblance']['reseau']:.2f} contre moyenne {ligne['vraisemblance']['moyenne']:.2f}")
    bilan = resumer(res)
    RESULTATS.write_text(json.dumps({"epoque": sauve["epoque"], "soin": SOIN, "vues": VUES, "ecrites": ECRITES,
                                     "bilan": bilan, "personnes": res}, ensure_ascii=False, indent=1), "utf-8")
    return bilan


def resumer(res):
    """Pour chaque façon : part des personnes dans la marge, mesure par mesure, et nombre médian de mesures sur 7."""
    facons = list(res[0]["ecarts"])
    bilan = {"personnes": len(res), "mesures": {}, "sur_7": {}, "vraisemblance": {}}
    for m in FORME:
        ok = [l for l in res if l["marge"][m] is not None]
        bilan["mesures"][m] = {f: float(np.mean([l["ecarts"][f][m] is not None and l["ecarts"][f][m] <= l["marge"][m]
                                                 for l in ok])) for f in facons}
    for f in facons:
        bilan["sur_7"][f] = float(np.median([l["dans_la_marge"][f] for l in res]))
    for f in ("reseau", "moyenne"):
        bilan["vraisemblance"][f] = float(np.mean([l["vraisemblance"][f] for l in res]))
    bilan["vraisemblance"]["mieux_que_moyenne"] = float(np.mean([l["vraisemblance"]["reseau"] < l["vraisemblance"]["moyenne"]
                                                                 for l in res]))
    return bilan


if __name__ == "__main__":
    b = tester(int(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(f"\n{b['personnes']} personnes jamais vues. Part des personnes où chaque façon est dans la marge naturelle :")
    print(f"{'mesure':20s}" + "".join(f"{f:>9s}" for f in b["sur_7"]))
    for m, v in b["mesures"].items():
        print(f"{m:20s}" + "".join(f"{x:9.0%}" for x in v.values()))
    print(f"{'médiane sur 7':20s}" + "".join(f"{x:9.1f}" for x in b["sur_7"].values()))
    v = b["vraisemblance"]
    print(f"vraisemblance des phrases cachées : réseau {v['reseau']:.3f}, moyenne {v['moyenne']:.3f} "
          f"(réseau meilleur pour {v['mieux_que_moyenne']:.0%} des personnes)")

"""La page entière : les lettres se tiennent-elles ensemble ? python -m ecriture.page

Les juges notent chaque caractère seul. Ici on regarde ce qu'ils ne voient pas, sur tous les caractères d'un même
scripteur, comparé à de vraies personnes (UJI : 60 personnes, mises à la même échelle et sur la même ligne) :
- ligne : l'écart-type du point le plus bas des caractères qui doivent toucher la ligne (en hauteur de « x ») ;
- taille : l'écart des hauteurs des petites lettres (a, c, e, m, n…), en part de leur hauteur moyenne ;
- pente : pour chaque lettre à hampe (l, h, k, b, d, t), l'écart-type de sa pente d'un exemple à l'autre, en degrés,
  moyenné sur ces lettres. Chaque lettre est comparée à elle-même : un b et un l n'ont pas la même pente naturelle.
Comme les vraies personnes n'ont que 2 exemples de chaque caractère, le réseau en écrit 2 aussi, sur 10 passages.
Plus c'est bas, plus la page est régulière. Limite : les vraies personnes ont écrit chaque caractère seul, dans une case.
Écrit modeles/page.json.
"""
import json

import numpy as np

from ecriture.ecrire import POSES, SOIN_PAGE, poser
from ecriture.groupes import DOSSIER, PERSONNE, SOIN
from ecriture.traits import en_traits, lire, redresser

FICHIER = DOSSIER / "page.json"
PETITES, HAMPES = "acemnorsuvwxz", "lhkbdt"
TIRAGES = 10


def mesures(lettres):
    """lettres : [(caractère, traits)] d'un même scripteur. {ligne, taille, pente} : plus c'est bas, plus c'est régulier."""
    bas, hauteurs, pentes = [], [], {}
    for c, traits in lettres:
        p = np.vstack(traits)
        if c in POSES:
            bas.append(p[:, 1].min())
        if c in PETITES:
            hauteurs.append(np.ptp(p[:, 1]))
        if c in HAMPES:
            x, y = p[:, 0] - p[:, 0].mean(), p[:, 1] - p[:, 1].mean()
            pentes.setdefault(c, []).append(np.degrees(np.arctan((x @ y) / max(y @ y, 1e-9))))
    pente = np.mean([np.std(v) for v in pentes.values() if len(v) > 1]) if any(len(v) > 1 for v in pentes.values()) else 0.0
    return {"ligne": float(np.std(bas)), "taille": float(np.std(hauteurs) / np.mean(hauteurs)), "pente": float(pente)}


def humains():
    """{personne: mesures} sur les vraies écritures UJI."""
    par_personne = {}
    for (c, personne, _), traits in redresser(lire()).items():
        if c in POSES or c in HAMPES:
            par_personne.setdefault(personne, []).append((c, traits))
    return {p: mesures(l) for p, l in sorted(par_personne.items())}


def reseau(plume, soin, tirages=TIRAGES):
    """Moyenne des mesures sur `tirages` passages de tous les caractères concernés : réseau brut, et avec la mise en page."""
    texte = "".join(sorted(set(plume.alphabet) & (POSES | set(HAMPES)))) * 2
    brut, pose = [], []
    for graine in range(tirages):
        lettres = [(c, en_traits(*d)) for c, d in zip(texte, plume.tracer(texte, PERSONNE, soin, graine, controle=False))]
        brut.append(mesures(lettres))
        pose.append(mesures([(c, poser(c, t, t)) for c, t in lettres]))
    moyenne = lambda m: {k: float(np.mean([x[k] for x in m])) for k in m[0]}
    return {"brut": moyenne(brut), "mise_en_page": moyenne(pose)}


def mesurer(plume):
    h = humains()
    tous = list(h.values())
    return {"humains": {"mediane": {k: float(np.median([x[k] for x in tous])) for k in tous[0]}, "imitee": h[PERSONNE],
                        "personnes": len(h)},
            "reseau": {str(s): reseau(plume, s) for s in sorted({SOIN, SOIN_PAGE})}, "soin_notes": SOIN, "soin_page": SOIN_PAGE}


if __name__ == "__main__":
    from ecriture.serveur import dernier_groupe
    resultat = mesurer(dernier_groupe()[1])
    FICHIER.write_text(json.dumps(resultat, indent=1), "utf-8")
    h, r = resultat["humains"], resultat["reseau"]
    print(f"{'':36}{'ligne':>8}{'taille':>8}{'pente':>8}")
    lignes = [(f"{h['personnes']} personnes (médiane)", h["mediane"]), ("personne imitée", h["imitee"])]
    lignes += [(f"réseau, soin {s}{', mise en page' if m == 'mise_en_page' else ''}", v[m]) for s, v in r.items() for m in v]
    for nom, m in lignes:
        print(f"{nom:36}{m['ligne']:8.3f}{m['taille']:8.1%}{m['pente']:7.1f}°")
    print(f"→ {FICHIER}")

"""Apprendre une nouvelle écriture : le réseau ne change pas, on cherche seulement son empreinte de style.

Chaque réseau (minuscules, majuscules, chiffres, ponctuation) a appris une empreinte de 24 nombres par personne de UJI.
Pour une nouvelle personne, on garde tous ses poids et on cherche l'empreinte qui explique le mieux ses lettres :
quelques centaines de petits pas, uniquement sur ces 24 nombres. Une écriture = une empreinte par réseau.

    python -m ecriture.style --verifier      # test sur UJI : appris sur l'essai 1, mesuré sur l'essai 2
"""
import copy
import json
import re
import sys

import numpy as np

from ecriture.groupes import DOSSIER, PERSONNE
from ecriture.reseau import assembler
from ecriture.traits import MAX_POINTS, SANS_JAMBE, en_sequence, redresser, sans_barre
from ecriture import majuscules, signes

DOSSIER_STYLES = DOSSIER / "styles"   # les écritures personnelles : jamais publiées (voir .gitignore)
NOM = re.compile(r"[a-z0-9_-]{1,30}")
MINIMUM = 4                           # en dessous, ce réseau garde l'écriture de la personne imitée

PAS_ADAM, TOURS = 0.03, 300
RAPPEL = 0.1  # tire doucement l'empreinte vers la moyenne des 60 personnes : elle reste dans ce que le réseau connaît


def _avec_place(stylo):
    """Ajoute une ligne libre à la table des empreintes ; renvoie son numéro."""
    stylo.p["S"] = np.vstack([stylo.p["S"], stylo.p["S"].mean(0, keepdims=True)])
    return len(stylo.p["S"]) - 1


def apprendre_empreinte(stylo, exemples, tours=TOURS, pas=PAS_ADAM, graine=0):
    """L'empreinte (24 nombres) qui explique le mieux `exemples` (c, _, _, positions, états) ; les poids ne bougent pas."""
    S = stylo.p["S"]
    try:
        n = _avec_place(stylo)
        moyenne = S.mean(0)
        lot = assembler(stylo, [(c, n, *reste) for c, _, *reste in exemples])
        m = v = np.zeros(S.shape[1])
        for t in range(1, tours + 1):
            _, _, g = stylo.perte(lot)
            d = g["S"][n] + RAPPEL * (stylo.p["S"][n] - moyenne)
            m, v = 0.9 * m + 0.1 * d, 0.999 * v + 0.001 * d ** 2
            stylo.p["S"][n] -= (pas * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)).astype(S.dtype)
        return stylo.p["S"][n].copy()
    finally:
        stylo.p["S"] = S


def perte_avec(stylo, exemples, empreinte):
    """Perte du geste (plus bas = mieux expliqué) de `exemples` écrits avec cette empreinte."""
    S = stylo.p["S"]
    try:
        n = _avec_place(stylo)
        stylo.p["S"][n] = empreinte
        return stylo.perte(assembler(stylo, [(c, n, *reste) for c, _, *reste in exemples]), gradients=False)[0]
    finally:
        stylo.p["S"] = S


def exemples_depuis(lettres, guides):
    """Les lettres écrites sur la page -> exemples comme ceux de UJI (même échelle, même ligne, mêmes pas).

    lettres : {caractère: [essai, ...]}, un essai = [trait, ...], un trait = [[x, y], ...] en pixels, y vers le bas.
    guides : {"ligne": y de la ligne d'écriture, "x": y du haut des petites lettres}, en pixels.
    Avec assez de petites lettres, on fait comme pour UJI (`redresser` : leur bas et leur haut médians) ; sinon les guides.
    """
    brut = {}
    for c, essais in lettres.items():
        for k, essai in enumerate(essais):
            traits = [np.array(t, float) * [1, -1] for t in essai if len(t) >= 1]
            if traits:
                brut[c, 0, k + 1] = traits
    if sum(c in SANS_JAMBE for c, _, _ in brut) >= 5:
        brut = redresser(brut)
    else:
        unite = float(guides["ligne"]) - float(guides["x"])
        brut = {cle: [(t + [0, float(guides["ligne"])]) / unite for t in traits] for cle, traits in brut.items()}
    exemples = []
    for (c, personne, essai), traits in sorted(brut.items()):
        pos, etats = en_sequence(sans_barre(traits) if c == "q" else signes.ranger(c, majuscules.ranger(c, traits)))
        if 2 <= len(pos) <= MAX_POINTS:
            exemples.append((c, personne, essai, pos.astype(np.float32), etats))
    return exemples


def apprendre_ecriture(plume, exemples, suivi=print):
    """Une empreinte par réseau de la plume (None s'il a moins de MINIMUM exemples). Travaille sur des copies."""
    empreintes = []
    for k, (stylo, lettres) in enumerate(plume.stylos):
        siens = [e for e in exemples if e[0] in lettres]
        if len(siens) < MINIMUM:
            empreintes.append(None)
            continue
        suivi(f"réseau {k + 1} / {len(plume.stylos)} : {len(siens)} lettres")
        empreintes.append(apprendre_empreinte(copy.deepcopy(stylo), siens))
    return empreintes


def enregistrer(nom, lettres, guides, empreintes):
    DOSSIER_STYLES.mkdir(parents=True, exist_ok=True)
    (DOSSIER_STYLES / f"{nom}.json").write_text(json.dumps({"lettres": lettres, "guides": guides}), "utf-8")
    np.savez(DOSSIER_STYLES / f"{nom}.npz", **{f"r{k}": e for k, e in enumerate(empreintes) if e is not None})


def _traits(essai):
    """Un essai écrit sur la page : liste de traits, un trait = points [x, y, temps, pression] (nombres seulement)."""
    return [[[float(v) for v in p[:4]] for p in t] for t in essai]


def sauver_donnees(nom, d):
    """Tout ce qui a été écrit sur la page, vérifié, dans DOSSIER_STYLES/<nom>.donnees.json (jamais publié)."""
    propre = {
        "guides": {k: float(v) for k, v in d.get("guides", {}).items()},
        "guides_phrases": {k: float(v) for k, v in d.get("guides_phrases", {}).items()},
        "lettres": {str(c)[:2]: [_traits(e) if e else [] for e in essais] for c, essais in d.get("lettres", {}).items()},   # les places comptent : 1re, 2e fois
        "phrases": {str(k)[:10]: {"texte": str(v["texte"])[:200], "traits": _traits(v["traits"])}
                    for k, v in d.get("phrases", {}).items() if v.get("traits")},
    }
    DOSSIER_STYLES.mkdir(parents=True, exist_ok=True)
    fichier = DOSSIER_STYLES / f"{nom}.donnees.json"
    if fichier.exists() and _ecrits(json.loads(fichier.read_text("utf-8"))) - _ecrits(propre):
        archiver(fichier, nom)   # quelque chose disparaît (effacé, ou perdu par le navigateur) : on garde l'ancien
    provisoire = fichier.with_suffix(".tmp")
    provisoire.write_text(json.dumps(propre), "utf-8")
    provisoire.replace(fichier)          # jamais un fichier à moitié écrit
    return fichier


def _ecrits(d):
    """Les essais non vides : {('lettre', 'a', 0), ('phrase', '3-1'), ...}."""
    return ({("lettre", c, k) for c, essais in d.get("lettres", {}).items() for k, e in enumerate(essais) if e}
            | {("phrase", k) for k, v in d.get("phrases", {}).items() if v.get("traits")})


def archiver(fichier, nom, garder=30):
    """Copie l'ancien fichier dans styles/archives/, en gardant les `garder` plus récents de ce nom."""
    import shutil
    import time
    dossier = DOSSIER_STYLES / "archives"
    dossier.mkdir(exist_ok=True)
    shutil.copy2(fichier, dossier / f"{nom}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    for vieux in sorted(dossier.glob(f"{nom}-*.json"))[:-garder]:
        vieux.unlink()


def ecritures():
    """Les écritures personnelles déjà apprises."""
    return sorted(f.stem for f in DOSSIER_STYLES.glob("*.npz")) if DOSSIER_STYLES.exists() else []


def style_de(plume, nom):
    """Le style à donner à la plume : une empreinte par réseau, ou la personne imitée là où il n'y en a pas."""
    if nom is None or not NOM.fullmatch(nom) or not (DOSSIER_STYLES / f"{nom}.npz").exists():
        return PERSONNE
    with np.load(DOSSIER_STYLES / f"{nom}.npz") as d:
        return [d[f"r{k}"] if f"r{k}" in d else PERSONNE for k in range(len(plume.stylos))]


def verifier(personnes=(0, 7, 13, 21, 28, 34, 41, 46, 52, 58), fois=10, fichier=DOSSIER / "style.json"):
    """Sur UJI, pour chaque personne : empreinte apprise sur son essai 1, puis deux questions.

    1. Explique-t-elle mieux son essai 2 (jamais vu) que la moyenne des 60 ou la personne imitée ? (perte du geste)
    2. Reste-t-elle lisible ? Chaque caractère tracé `fois` fois, réseau seul, soin officiel, lu par les deux juges.
    Limite : ces 60 personnes ont aidé à entraîner le réseau ; une écriture vraiment nouvelle peut faire moins bien.
    """
    import time
    from ecriture.groupes import MAJUSCULES, SOIN, preparer
    from ecriture.lecteur import reconnu
    from ecriture.serveur import dernier_groupe
    from ecriture.traits import charger
    _, plume, _, _ = dernier_groupe()
    numeros = [MAJUSCULES - 1, *range(MAJUSCULES, MAJUSCULES + len(plume.stylos) - 1)]   # comme dernier_groupe
    juges = [preparer(n)[1] for n in numeros]
    exemples = charger()[1]

    def lisible(stylo, lettres, juge, style):
        dessins = stylo.tracer("".join(c * fois for c in lettres), style, SOIN, graine=11, controle=False)
        lu = juge[0].lire(dessins), juge[1].lire(dessins)
        return np.mean([reconnu(c, lu[0][k]) or reconnu(c, lu[1][k]) for k, c in enumerate("".join(c * fois for c in lettres))])

    resultats = {"imitee": {}, "personnes": {}}
    for k, (stylo, lettres) in enumerate(plume.stylos):
        resultats["imitee"][k] = float(lisible(stylo, lettres, juges[k], PERSONNE))
    print("personne imitée, lisible :", resultats["imitee"], flush=True)
    for p in personnes:
        t, ligne = time.time(), {}
        for k, (stylo, lettres) in enumerate(plume.stylos):
            a, b = ([e for e in exemples if e[1] == p and e[2] == n and e[0] in lettres] for n in (1, 2))
            if len(a) < MINIMUM or not b:
                continue
            e = apprendre_empreinte(copy.deepcopy(stylo), a)
            ligne[k] = {"apprise": perte_avec(stylo, b, e), "moyenne": perte_avec(stylo, b, stylo.p["S"].mean(0)),
                        "imitee": perte_avec(stylo, b, stylo.p["S"][PERSONNE]), "lisible": float(lisible(stylo, lettres, juges[k], e))}
        resultats["personnes"][p] = ligne
        print(p, f"{time.time() - t:.0f} s", {k: {n: round(v, 3) for n, v in x.items()} for k, x in ligne.items()}, flush=True)
        fichier.write_text(json.dumps(resultats, indent=1), "utf-8")
    return resultats


if __name__ == "__main__":
    if "--verifier" in sys.argv:
        verifier()

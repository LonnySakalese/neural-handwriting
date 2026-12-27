"""Mesurer le geste d'une phrase écrite : position, temps, relevés, application, espaces.

Une phrase écrite = des traits, un trait = des points [x, y, temps en ms, pression], en pixels (y vers le bas).
Tout est ramené à la hauteur des guides (1 = de la ligne d'écriture à la ligne pointillée), puis les longueurs à la
taille mesurée de l'écriture elle-même : une écriture plus grande n'a pas « plus d'espace » pour autant.

Le réseau se mesure de la même façon (ses pages sont déjà en hauteurs de x, ligne à y = 0), sauf le temps :
il trace point par point, sans horloge réelle, donc pas de vitesse ni de durée pour lui.

    python -m ecriture.geste lonny     # ta variation naturelle, puis le réseau comparé à elle
"""
import json
import sys

import numpy as np

PAS = 0.1           # rééchantillonnage des traits, en hauteurs de guide
FENETRE = 3         # un extrême doit dominer 3 voisins de chaque côté (évite les tremblements)

# Ce que chaque mesure veut dire, pour la page. (nom, unité, explication)
MESURES = {
    "duree": ("s", "Temps total pour écrire la phrase"),
    "part_en_l_air": ("%", "Part du temps passé stylo levé"),
    "duree_trait": ("ms", "Durée médiane d'un trait, stylo posé"),
    "releve": ("ms", "Durée médiane d'un relevé, entre deux traits"),
    "releves_par_lettre": ("", "Nombre de levers de stylo par lettre"),
    "vitesse": ("tailles/s", "Vitesse du stylo posé"),
    "fluidite": ("", "À-coups de vitesse par taille d'encre (plus bas = plus fluide)"),
    "taille": ("guide", "Hauteur des petites lettres, comparée au guide"),
    "ligne": ("guide", "Hauteur du bas des lettres au-dessus de la ligne bleue"),
    "ondulation": ("taille", "Combien le bas des lettres ondule autour de ta ligne"),
    "derive": ("°", "La ligne monte (+) ou descend (−)"),
    "pente": ("°", "Pente des traits qui descendent ; + = penche à droite"),
    "largeur_lettre": ("taille", "Largeur moyenne d'une lettre"),
    "espace_lettres": ("taille", "Espace médian entre deux morceaux d'un même mot"),
    "espace_mots": ("taille", "Espace médian entre deux mots"),
    "marge": ("guide", "Où commence la phrase, depuis le bord gauche"),
}
TEMPS = {"duree", "part_en_l_air", "duree_trait", "releve", "vitesse", "fluidite"}
FORME = [m for m in MESURES if m not in TEMPS and m not in ("taille", "marge", "ligne")]  # comparables au réseau


def _reechantillonner(p):
    """Points régulièrement espacés de PAS le long du trait (x, y seulement)."""
    if len(p) < 2:
        return p[:, :2]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    if d[-1] < PAS:
        return p[[0, -1], :2]
    s = np.arange(0, d[-1], PAS)
    return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]


def _extremes(y):
    """Indices des minimums et maximums locaux nets de y."""
    mins, maxs = [], []
    for i in range(1, len(y) - 1):     # les bouts d'un trait ne comptent pas : il commence et finit n'importe où
        a, b = max(0, i - FENETRE), min(len(y), i + FENETRE + 1)
        if y[i] == y[a:b].min() and y[a:b].max() - y[i] > 0.05:
            mins.append(i)
        elif y[i] == y[a:b].max() and y[i] - y[a:b].min() > 0.05:
            maxs.append(i)
    return mins, maxs


def _blocs(traits):
    """Morceaux d'encre séparés le long de x : [début, fin] de chaque morceau, de gauche à droite."""
    zones = sorted([t[:, 0].min(), t[:, 0].max()] for t in traits)
    blocs = [zones[0]]
    for a, b in zones[1:]:
        if a <= blocs[-1][1] + 0.02:
            blocs[-1][1] = max(blocs[-1][1], b)
        else:
            blocs.append([a, b])
    return blocs


def mesurer(traits, texte, ligne=0.0, unite=1.0):
    """Toutes les mesures d'une phrase (None quand elles ne se calculent pas). Voir MESURES."""
    bruts = [np.array(t, float) for t in traits if len(t)]
    if not bruts:
        return {m: None for m in MESURES}
    # Hauteurs de guide : x vers la droite, y vers le haut, ligne d'écriture à 0.
    traits = [np.c_[t[:, 0] / unite, (ligne - t[:, 1]) / unite, t[:, 2:]] for t in bruts]
    lettres = max(1, sum(not c.isspace() for c in texte))
    r = {m: None for m in MESURES}

    # --- Position et taille : les creux des tracés tombent sur la ligne, les sommets à la hauteur d'un x.
    creux, sommets, segments = [], [], []
    for t in traits:
        q = _reechantillonner(t)
        mins, maxs = _extremes(q[:, 1])
        creux += [q[i] for i in mins]
        sommets += [q[i] for i in maxs]
        segments.append(np.diff(q, axis=0))
    creux, sommets = np.array(creux).reshape(-1, 2), np.array(sommets).reshape(-1, 2)
    if len(creux) >= 3 and len(sommets) >= 3:
        base = float(np.median(creux[:, 1]))
        taille = float(np.median(sommets[:, 1])) - base
        if taille > 0.1:
            proches = creux[np.abs(creux[:, 1] - base) < 0.35 * taille]   # sans les jambes des g, p, y…
            r["taille"], r["ligne"] = taille, base
            if len(proches) >= 3 and np.ptp(proches[:, 0]) > 0:
                pente_ligne, origine = np.polyfit(proches[:, 0], proches[:, 1], 1)
                r["derive"] = float(np.degrees(np.arctan(pente_ligne)))
                r["ondulation"] = float(np.std(proches[:, 1] - (pente_ligne * proches[:, 0] + origine)) / taille)
    taille = r["taille"] or 1.0

    # --- Pente : chaque descente entière (du haut au bas d'un jambage), de son point haut à son point bas.
    angles, poids = [], []
    for d in segments:
        descend = (d[:, 1] < 0) & (np.abs(d[:, 1]) > 0.5 * np.abs(d[:, 0])) if len(d) else np.zeros(0, bool)
        i = 0
        while i < len(descend):
            if not descend[i]:
                i += 1
                continue
            j = i
            while j < len(descend) and descend[j]:
                j += 1
            dx, dy = d[i:j].sum(0)
            if -dy >= 0.4 * (r["taille"] or 1):                 # assez haute pour être un jambage
                angles.append(np.degrees(np.arctan2(-dx, -dy)))
                poids.append(-dy)
            i = j
    if len(angles) >= 3:
        angles, poids = np.array(angles), np.array(poids)
        ordre = np.argsort(angles)
        cumul = np.cumsum(poids[ordre])
        r["pente"] = float(angles[ordre][np.searchsorted(cumul, cumul[-1] / 2)])

    # --- Espaces : les trous entre morceaux d'encre ; les plus grands, autant qu'il y a d'espaces dans le texte, sont entre les mots.
    blocs = _blocs(traits)
    trous = np.array([b[0] - a[1] for a, b in zip(blocs, blocs[1:])])
    nb_mots = texte.strip().count(" ")
    entre_mots = np.sort(trous)[::-1][:nb_mots] if len(trous) >= nb_mots else trous
    entre_lettres = np.sort(trous)[::-1][nb_mots:] if len(trous) > nb_mots else np.array([])
    if nb_mots and len(entre_mots):
        r["espace_mots"] = float(np.median(entre_mots)) / taille
    if len(entre_lettres):
        r["espace_lettres"] = float(np.median(entre_lettres)) / taille
    largeur = blocs[-1][1] - blocs[0][0] - entre_mots.sum()
    r["largeur_lettre"] = float(largeur / (lettres - nb_mots if lettres > nb_mots else lettres)) / taille
    r["marge"] = float(blocs[0][0])
    r["releves_par_lettre"] = (len(traits) - 1) / lettres

    # --- Temps (seulement si les points ont une heure) : durée, relevés, vitesse, fluidité.
    # Les relevés demandent l'heure réelle (en ms depuis 1970) ; les premiers enregistrements n'avaient que le temps
    # de chaque trait, stylo posé : pour eux, ni durée totale ni relevés.
    if all(t.shape[1] >= 3 for t in traits):
        debuts, fins = np.array([t[0, 2] for t in traits]), np.array([t[-1, 2] for t in traits])
        poses = fins - debuts
        r["duree_trait"] = float(np.median(poses))
        if debuts[0] > 1e12:
            en_l_air = debuts[1:] - fins[:-1]
            total = fins[-1] - debuts[0]
            if total > 0:
                r["duree"] = float(total / 1000)
                r["part_en_l_air"] = float(100 * en_l_air.clip(0).sum() / total)
                if len(en_l_air):
                    r["releve"] = float(np.median(en_l_air))
        encre = sum(np.hypot(*np.diff(t[:, :2], axis=0).T).sum() for t in traits)
        if poses.sum() > 0:
            r["vitesse"] = float(encre / taille / (poses.sum() / 1000))
        pics = 0
        for t in traits:
            dt = np.diff(t[:, 2])
            ok = dt > 0
            if ok.sum() < 7:
                continue
            v = np.hypot(*np.diff(t[:, :2], axis=0)[ok].T) / dt[ok]
            v = np.convolve(v, np.ones(5) / 5, mode="valid")
            pics += sum(1 for i in range(1, len(v) - 1) if v[i] > v[i - 1] and v[i] >= v[i + 1] and v[i] > 0.2 * v.mean())
        if encre > 0:
            r["fluidite"] = float(pics / (encre / taille))
    return r


def donnees(nom):
    from ecriture.style import DOSSIER_STYLES, NOM
    if not NOM.fullmatch(nom):
        raise ValueError(nom)
    return json.loads((DOSSIER_STYLES / f"{nom}.donnees.json").read_text("utf-8"))


def mesurer_phrases(d, seance_voulue=1):
    """{numéro de phrase: [mesures du 1er essai, mesures du 2e essai]} pour les phrases écrites deux fois."""
    g = d["guides_phrases"]
    unite = g["ligne"] - g["x"]
    res = {}
    for cle, v in d["phrases"].items():
        seance, k, fois = cle_phrase(cle)
        if seance == seance_voulue:
            res.setdefault(k, [None, None])[fois] = (v["texte"], mesurer(v["traits"], v["texte"], g["ligne"], unite))
    return {k: v for k, v in sorted(res.items()) if None not in v}


def cle_phrase(cle):
    """'3-1' (séance 1) ou 's2-3-1' -> (séance, numéro de phrase, essai)."""
    morceaux = cle.split("-")
    seance = int(morceaux.pop(0)[1:]) if morceaux[0].startswith("s") else 1
    return seance, int(morceaux[0]), int(morceaux[1])


def seances(d):
    return sorted({cle_phrase(c)[0] for c in d["phrases"]})


def comparer(nom, tirages=5, suivi=print, seance=None):
    """Ta variation naturelle (essai 1 contre essai 2), puis le réseau, avec ton écriture et avec celle de base.

    Pour chaque mesure : ta variation = médiane sur les phrases de |essai 1 − essai 2| ;
    écart du réseau = médiane sur les phrases de |réseau − moyenne de tes deux essais| (moyenne de `tirages` tirages).
    Le réseau est « dans ta marge » si son écart ne dépasse pas ta variation.
    """
    from ecriture.ecrire import SOIN_PAGE, ecrire
    from ecriture.serveur import dernier_groupe
    from ecriture.style import style_de
    from ecriture.groupes import PERSONNE
    d = donnees(nom)
    seance = seance or max(seances(d))
    paires = mesurer_phrases(d, seance)
    _, plume, lettres, _ = dernier_groupe()
    styles = {"tienne": style_de(plume, nom), "base": PERSONNE}
    reseau = {s: {} for s in styles}
    for k, ((texte, _), _) in paires.items():
        suivi(f"phrase {k + 1} / {len(paires)}")
        for s, style in styles.items():
            lignes = []
            for g in range(tirages):
                page = ecrire(plume, texte, style=style, soin=SOIN_PAGE, largeur=200, graine=g, lettres=lettres, controle=False, lieur=None)
                lignes.append(mesurer(page["traits"], texte))
            reseau[s][k] = {m: _moyenne([l[m] for l in lignes]) for m in MESURES}
    table = {}
    for m in MESURES:
        toi = [(a[1][m], b[1][m]) for a, b in paires.values()]
        variation = _mediane([abs(x - y) for x, y in toi if x is not None and y is not None])
        ligne_m = {"toi": _mediane([(x + y) / 2 for x, y in toi if x is not None and y is not None]), "variation": variation}
        for s in styles:   # la taille, la ligne et la marge du réseau viennent de la page, pas de lui : pas comparées
            ecarts = [abs(reseau[s][k][m] - (a[1][m] + b[1][m]) / 2) for k, (a, b) in paires.items()
                      if m in FORME and reseau[s][k][m] is not None and a[1][m] is not None and b[1][m] is not None]
            ligne_m[s] = _mediane([reseau[s][k][m] for k in paires if m in FORME and reseau[s][k][m] is not None])
            ligne_m["ecart_" + s] = _mediane(ecarts)
        table[m] = ligne_m
    return {"phrases": {k: {"texte": a[0], "essais": [a[1], b[1]], "reseau": {s: reseau[s][k] for s in styles}}
                        for k, (a, b) in paires.items()}, "table": table, "tirages": tirages, "seance": seance}


def _moyenne(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _mediane(v):
    return float(np.median(v)) if v else None


if __name__ == "__main__":
    from ecriture.style import DOSSIER_STYLES
    nom = sys.argv[1] if len(sys.argv) > 1 else "moi"
    res = comparer(nom)
    (DOSSIER_STYLES / f"{nom}.mesures.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    print(f"{'mesure':20s} {'toi':>8s} {'ta var.':>8s} {'réseau(t)':>10s} {'écart':>7s} {'réseau(b)':>10s} {'écart':>7s}")
    for m, l in res["table"].items():
        f = lambda x: "—" if x is None else f"{x:.2f}"
        print(f"{m:20s} {f(l['toi']):>8s} {f(l['variation']):>8s} {f(l['tienne']):>10s} {f(l['ecart_tienne']):>7s} {f(l['base']):>10s} {f(l['ecart_base']):>7s}")

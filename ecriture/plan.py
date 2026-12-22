"""La machine à états : le plan de chaque lettre, étape par étape, et le contrôle d'un tracé.

Une étape va d'un sommet à un creux (ou l'inverse). Pour chacune, le plan retient la forme des vrais
exemples : le déplacement (dx, dy) et l'arrondi (de quel côté le trait se courbe, et de combien).
"""
import numpy as np

from ecriture.traits import croisement, en_traits

SEUIL_ETAPE = 0.25   # hauteur minimale d'une montée ou d'une descente
ECART_MIN = 0.08
ACCROCHE = "kzAEFHKQTXYZ457!?;:\"€¨"  # lettres dont les traits suivants se posent sur les précédents, guidés par le contrôleur


def decouper(trait):
    """Indices des sommets et des creux d'un trait (même règle que `traits.montees`)."""
    y, coupes, haut, bas, sens = trait[:, 1], [], 0, 0, 0
    for i in range(len(y)):
        haut, bas = (i if y[i] > y[haut] else haut), (i if y[i] < y[bas] else bas)
        if sens >= 0 and y[i] < y[haut] - SEUIL_ETAPE:
            coupes.append(haut)
            sens, bas = -1, i
        elif sens <= 0 and y[i] > y[bas] + SEUIL_ETAPE:
            coupes.append(bas)
            sens, haut = 1, i
    return coupes


def _forme(segment):
    d = segment[-1] - segment[0]
    v = segment - segment[0]
    corde = np.hypot(*d)
    arrondi = (d[0] * v[:, 1] - d[1] * v[:, 0]).mean() / corde if corde > 0.1 else 0.0
    return [d[0], d[1], 2 * arrondi]


def formes(pos, etats):
    """(nombre de sommets et creux de chaque trait, forme de chaque étape). Le départ d'un trait est une étape."""
    signature, etapes = [], []
    for trait in en_traits(pos, etats):
        coupes = decouper(trait)
        signature.append(len(coupes))
        etapes.append([*(trait[0] - pos[0]), 0.0])
        bornes = [0, *coupes, len(trait) - 1]
        etapes += [_forme(trait[a:b + 1]) for a, b in zip(bornes[:-1], bornes[1:])]
    return signature, np.array(etapes)


def _appui(trait, hauteur):
    """Le point du dernier morceau du trait (après son dernier sommet ou creux) à cette hauteur.

    `hauteur` est relative au trait : 0 = son point le plus bas, 1 = le plus haut.
    """
    coupes = decouper(trait)
    morceau = trait[coupes[-1] if coupes else 0:]
    y = trait[:, 1].min() + hauteur * np.ptp(trait[:, 1])
    return np.array([morceau[np.abs(morceau[:, 1] - y).argmin(), 0], y])


def _reperes(precedents, y):
    """Les repères possibles pour poser le trait suivant : hauteurs {nom: (origine, échelle)} et côtés {nom: origine}."""
    premier, dernier = precedents[0], precedents[-1]
    echelle = lambda t: np.ptp(t[:, 1]) if np.ptp(t[:, 1]) > 0.3 else 1.0  # un point ne peut pas servir d'échelle
    hauteurs = {nom: (t[:, 1].min(), echelle(t)) for nom, t in (("premier", premier), ("dernier", dernier))}
    cotes = {"appui": lambda: _appui(premier, (y - hauteurs["premier"][0]) / hauteurs["premier"][1])[0],
             "depart": lambda: premier[0, 0], "fin": lambda: dernier[-1, 0], "gauche": lambda: premier[:, 0].min(),
             "droite": lambda: premier[:, 0].max()}
    return hauteurs, cotes


def _accrocher(exemples):
    """Comment chaque trait s'accroche aux précédents, dans les vrais exemples : une fiche par trait après le premier.

    Pour la hauteur et pour le côté, on garde le repère le plus régulier d'une personne à l'autre.
    """
    lettres, fiches = [en_traits(e[3], e[4]) for e in exemples], []
    for n in range(1, len(lettres[0])):
        y, x = {}, {}
        for t in lettres:
            hauteurs, cotes = _reperes(t[:n], t[n][0, 1])
            for nom, (origine, echelle) in hauteurs.items():
                y.setdefault(nom, []).append(((t[n][0, 1] - origine) / echelle, echelle))
            for nom, origine in cotes.items():
                x.setdefault(nom, []).append(t[n][0, 0] - origine())
        ecart = lambda v: np.abs(v - np.median(v)).mean()
        haut = min(y, key=lambda k: ecart(np.array(y[k])[:, 0]) * np.median(np.array(y[k])[:, 1]))
        # À régularité voisine, on préfère l'appui : le trait touche alors forcément le premier.
        cote = min(x, key=lambda k: ecart(np.array(x[k])) * (0.8 if k == "appui" else 1))
        barres = np.array([_barre(t[n]) for t in lettres])
        fiches.append({"hauteur": [haut, float(np.median(np.array(y[haut])[:, 0]))], "cote": [cote, float(np.median(x[cote]))],
                       "barre": np.quantile(barres, [0.02, 0.98], axis=0).tolist(),
                       "croise": all(any(croisement(a, t[n]) is not None for a in t[:n]) for t in lettres),
                       "contact": float(np.quantile([_contact(t[:n], t[n]) for t in lettres], 0.95))})
    return fiches


def _contact(precedents, trait):
    """Distance entre un trait et l'encre déjà posée."""
    encre = np.vstack(precedents)
    return np.hypot(*(encre[:, None] - trait[None]).T).min()


def _barre(trait):
    """Longueur du trait et montée entre son départ et son arrivée."""
    return [np.hypot(*np.diff(trait, axis=0).T).sum(), trait[-1, 1] - trait[0, 1]]


def viser(plan, pos, etats, point):
    """Le stylo est levé et le réseau veut le poser en `point` : renvoie où le poser vraiment.

    Sans plan d'accroche, c'est `point`. Sinon la cible est calculée depuis les traits réellement tracés,
    pas depuis un déplacement fixe.
    """
    traits, fiches = en_traits(pos, etats), plan.get("accroche", [])
    if len(traits) > len(fiches):
        return point
    fiche = fiches[len(traits) - 1]
    (haut, hauteur), (cote, ecart) = fiche["hauteur"], fiche["cote"]
    origine, echelle = _reperes(traits, 0)[0][haut]
    y = origine + hauteur * echelle
    return np.array([_reperes(traits, y)[1][cote]() + ecart, y])


def _accroche_bonne(fiches, traits):
    """Chaque trait fini a-t-il la bonne longueur et la bonne pente, et touche-t-il les précédents comme il le doit ?"""
    for n, (fiche, trait) in enumerate(zip(fiches, traits[1:]), 1):
        (bas, haut), barre = np.array(fiche["barre"]), np.array(_barre(trait))
        if (barre < bas).any() or (barre > haut).any() or _contact(traits[:n], trait) > fiche["contact"] + 0.05:
            return False
        if fiche["croise"] and not any(croisement(a, trait) is not None for a in traits[:n]):
            return False
    return True


def planifier(exemples, accroche=False):
    """Le plan d'une lettre, tiré de ses bons exemples. `accroche` : chaque trait se pose sur les précédents."""
    vus = [formes(e[3], e[4]) for e in exemples]
    longueurs = np.array([sum(np.hypot(*np.diff(t, axis=0).T).sum() for t in en_traits(e[3], e[4])) for e in exemples])
    longueur = max(float(np.median(longueurs)), 0.15)  # un point n'a pas de longueur
    bas, haut = np.quantile(longueurs / longueur, [0.02, 0.98])
    modeles = []
    for s in sorted({tuple(s) for s, _ in vus}):
        f = np.array([e for t, e in vus if tuple(t) == s])
        if len(f) < max(3, 0.03 * len(vus)):
            continue
        moyenne, ecart = f.mean(0), np.maximum(f.std(0), ECART_MIN)
        pire = np.abs((f - moyenne) / ecart).max((1, 2))
        modeles.append({"signature": list(s), "moyenne": moyenne.tolist(), "ecart": ecart.tolist(),
                        "limite": float(np.quantile(pire, 0.98)) * 1.1})
    plan = {"longueur": longueur, "min": float(bas) * 0.9, "max": float(haut) * 1.1, "modeles": modeles}
    return {**plan, "accroche": _accrocher(exemples)} if accroche else plan


def _distance(modele, etapes):
    """Écart à un modèle (plus c'est petit, plus ça ressemble)."""
    ecart = np.array(modele["ecart"])
    return float((((etapes - modele["moyenne"]) / ecart) ** 2 + 2 * np.log(ecart)).sum())


def juger(plans, lettre, pos, etats, avancement, fini):
    """"bon", "etape" (reprendre à la dernière étape correcte) ou "lettre" (tout refaire)."""
    plan = plans[lettre]
    if avancement > plan["max"] or (fini and avancement < plan["min"]):
        return "etape"
    signature, etapes = formes(pos, etats)
    if not fini:
        etapes = etapes[:-1]  # la dernière étape n'est pas terminée
    correct = False
    for m in plan["modeles"]:
        s, k = m["signature"], len(signature)
        suit = s == signature if fini else (len(s) >= k and s[:k - 1] == signature[:-1] and s[k - 1] >= signature[-1])
        if suit and len(etapes):
            n = len(etapes)
            z = np.abs((etapes - np.array(m["moyenne"])[:n]) / np.array(m["ecart"])[:n]).max()
            correct |= z <= m["limite"]
        else:
            correct |= suit
    if not correct:
        return "etape"
    traits = en_traits(pos, etats)
    if "accroche" in plan and not _accroche_bonne(plan["accroche"], traits if fini else traits[:-1]):
        return "etape"
    if fini:  # une lettre jumelle, faite des mêmes étapes, ressemble-t-elle davantage ?
        d = {c: min((_distance(m, etapes) for m in p["modeles"] if m["signature"] == signature), default=np.inf)
             for c, p in plans.items()}
        if d[lettre] > min(d.values()):
            return "lettre"
    return "bon"

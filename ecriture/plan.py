"""La machine à états : le plan de chaque lettre, étape par étape, et le contrôle d'un tracé.

Une étape va d'un sommet à un creux (ou l'inverse). Pour chacune, le plan retient la forme des vrais
exemples : le déplacement (dx, dy) et l'arrondi (de quel côté le trait se courbe, et de combien).
"""
import numpy as np

from ecriture.traits import en_traits

SEUIL_ETAPE = 0.25   # hauteur minimale d'une montée ou d'une descente
ECART_MIN = 0.08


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


def planifier(exemples):
    """Le plan d'une lettre, tiré de ses bons exemples."""
    vus = [formes(e[3], e[4]) for e in exemples]
    longueurs = np.array([sum(np.hypot(*np.diff(t, axis=0).T).sum() for t in en_traits(e[3], e[4])) for e in exemples])
    longueur = float(np.median(longueurs))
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
    return {"longueur": longueur, "min": float(bas) * 0.9, "max": float(haut) * 1.1, "modeles": modeles}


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
    if fini:  # une lettre jumelle, faite des mêmes étapes, ressemble-t-elle davantage ?
        d = {c: min((_distance(m, etapes) for m in p["modeles"] if m["signature"] == signature), default=np.inf)
             for c, p in plans.items()}
        if d[lettre] > min(d.values()):
            return "lettre"
    return "bon"

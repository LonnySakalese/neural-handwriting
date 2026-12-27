"""Découper une phrase écrite en caractères : le texte est connu, pas l'endroit où chaque caractère commence.

C'est l'« alignement forcé » de la reconnaissance de la parole, appliqué au stylo. L'outil doit marcher pour n'importe
qui : tout se règle sur une moitié des 170 personnes de BRUSH (numéro pair) et se note sur l'autre (numéro impair),
où chaque point porte la vraie réponse. Une écriture enregistrée sur la page n'est qu'un cas de plus.

Rien ici ne lit la réponse pour découper : la ligne et la taille de l'écriture se trouvent dans l'encre seule.

    python -m ecriture.decoupe            # note des méthodes sur les personnes de test
"""
import json
import sys
from pathlib import Path

import numpy as np

from ecriture.geste import _extremes, _reechantillonner

FICHIER_LARGEURS = Path(__file__).with_name("modeles") / "largeurs.json"
ESPACE = 1.0   # largeur supposée d'une espace entre deux mots, en hauteurs de x


# --- repères : ligne d'écriture et taille, depuis l'encre seule ------------------------------------------
def reperes(traits):
    """(ligne, taille) d'une écriture, y vers le haut, dans l'unité des traits. Les creux tombent sur la ligne,
    les sommets à la hauteur d'un x (comme geste.mesurer), après une première échelle grossière."""
    hauteurs = [np.ptp(t[:, 1]) for t in traits if len(t) > 2 and np.ptp(t[:, 1]) > 0]
    echelle = float(np.median(hauteurs)) if hauteurs else 1.0
    creux, sommets = [], []
    for t in traits:
        q = _reechantillonner(t[:, :2] / echelle)
        mins, maxs = _extremes(q[:, 1])
        creux += [q[i, 1] for i in mins]
        sommets += [q[i, 1] for i in maxs]
    if len(creux) < 3 or len(sommets) < 3:
        ys = np.concatenate([t[:, 1] for t in traits])
        return float(ys.min()), float(np.ptp(ys) / 2 or 1.0)
    ligne, haut = np.median(creux), np.median(sommets)
    return float(ligne * echelle), float(max(haut - ligne, 0.1) * echelle)


def normaliser(traits):
    """Traits (y vers le haut) ramenés à : ligne à y = 0, un x de haut, début à x = 0."""
    ligne, taille = reperes(traits)
    x0 = min(t[:, 0].min() for t in traits)
    return [np.c_[(t[:, 0] - x0) / taille, (t[:, 1] - ligne) / taille] for t in traits]


# --- BRUSH : une phrase en traits, avec la vraie réponse à côté (pour noter seulement) --------------------
def phrase_brush(points):
    """points BRUSH (x, y vers le bas, lever, numéro du caractère) -> (traits normalisés, numéros par trait)."""
    p = np.asarray(points, float)
    coupes = np.flatnonzero(p[:-1, 2] > 0) + 1
    morceaux = [m for m in np.split(p, coupes) if len(m)]
    traits = normaliser([np.c_[m[:, 0], -m[:, 1]] for m in morceaux])
    return traits, [m[:, 3].astype(int) for m in morceaux]


def personnes(phrases, parite):
    return [x for x in phrases if x[1] % 2 == parite]


# --- traits remis plus tard : points des i, barres des t, accents… -----------------------------------------
def remis_plus_tard(traits):
    """True pour un trait ajouté après coup : il revient en arrière, au-dessus d'encre déjà écrite."""
    marques, droite = [], -np.inf
    for t in traits:
        centre = (t[:, 0].min() + t[:, 0].max()) / 2
        court = np.hypot(*np.diff(t, axis=0).T).sum() < 1.5 if len(t) > 1 else True
        marques.append(bool(len(marques)) and centre < droite - 0.2 and court)
        droite = max(droite, t[:, 0].max())
    return marques


# --- largeurs habituelles des caractères, apprises sur les personnes de réglage -----------------------------
def apprendre_largeurs(phrases):
    """Largeur médiane de chaque caractère (hauteurs de x), d'après la vraie réponse, sur les phrases données."""
    vues = {}
    for texte, _, points in phrases:
        traits, numeros = phrase_brush(points)
        xs, ns = np.concatenate([t[:, 0] for t in traits]), np.concatenate(numeros)
        for k in set(ns) - {-1}:
            if 0 <= k < len(texte) and not texte[k].isspace():
                vues.setdefault(texte[k], []).append(float(np.ptp(xs[ns == k])))
    return {c: float(np.median(v)) for c, v in vues.items() if len(v) >= 5}


def largeurs():
    return json.loads(FICHIER_LARGEURS.read_text("utf-8")) if FICHIER_LARGEURS.exists() else {}


# --- méthode de référence : couper l'encre en largeurs proportionnelles ------------------------------------
def intervalles(texte, debut, fin, larg):
    """Pour chaque caractère du texte, [x début, x fin] : la largeur de l'encre partagée selon les largeurs habituelles."""
    w = np.array([ESPACE if c.isspace() else larg.get(c, 0.8) for c in texte])
    bornes = debut + np.r_[0, np.cumsum(w)] / w.sum() * (fin - debut)
    return bornes


def decouper_proportionnel(traits, texte, larg):
    """Un numéro de caractère pour chaque point : d'après sa place en x (référence sans réseau)."""
    xs = np.concatenate([t[:, 0] for t in traits])
    bornes = intervalles(texte, xs.min(), xs.max(), larg)
    sortie = []
    for t in traits:
        k = np.clip(np.searchsorted(bornes, t[:, 0], side="right") - 1, 0, len(texte) - 1)
        # une espace n'a pas d'encre : le point va au caractère le plus proche
        for i in np.flatnonzero([texte[j].isspace() for j in k]):
            j = k[i]
            k[i] = j - 1 if t[i, 0] - bornes[j] < bornes[j + 1] - t[i, 0] and j > 0 else min(j + 1, len(texte) - 1)
        sortie.append(k)
    return sortie


# --- morceaux : l'encre coupée aux levers de stylo et aux creux des traits ---------------------------------
def morceaux(traits):
    """[(trait, début, fin, après un lever)] : chaque trait coupé à ses creux (là où deux lettres attachées se rejoignent)."""
    sortie = []
    for n, t in enumerate(traits):
        coupes = [i for i in _extremes(t[:, 1])[0] if 3 <= i <= len(t) - 3] if len(t) >= 7 else []
        bornes = [0, *coupes, len(t)]
        for k, (a, b) in enumerate(zip(bornes[:-1], bornes[1:])):
            sortie.append((n, a, b, k == 0))
    return sortie


def _etiquettes_morceaux(pieces, numeros):
    """Vraie réponse par morceau : le numéro de caractère le plus fréquent dans ses points."""
    sortie = []
    for n, a, b, _ in pieces:
        v = numeros[n][a:b]
        v = v[v >= 0]
        sortie.append(int(np.bincount(v).argmax()) if len(v) else -1)
    return sortie


class Modele:
    """Les indices du découpage, appris sur les personnes de réglage (la vraie réponse sert seulement ici)."""

    def __init__(self, d):
        self.d = d

    @staticmethod
    def apprendre(phrases):
        nb, larg, ecarts, fins = {}, {}, {"espace": [], "colle": []}, {"lever": [0, 0], "creux": [0, 0]}
        for texte, _, points in phrases:
            traits, numeros = phrase_brush(points)
            pieces = morceaux(traits)
            vrais = _etiquettes_morceaux(pieces, numeros)
            for i in range(1, len(pieces)):
                genre = "lever" if pieces[i][3] else "creux"
                fins[genre][0] += vrais[i] != vrais[i - 1]
                fins[genre][1] += 1
            groupes = {}
            for p, k in zip(pieces, vrais):
                if k >= 0:
                    groupes.setdefault(k, []).append(p)
            ordre = sorted(groupes)
            for k in ordre:
                if k < len(texte) and not texte[k].isspace():
                    xs = np.concatenate([traits[n][a:b, 0] for n, a, b, _ in groupes[k]])
                    nb.setdefault(texte[k], []).append(len(groupes[k]))
                    larg.setdefault(texte[k], []).append(float(np.ptp(xs)))
            for k1, k2 in zip(ordre[:-1], ordre[1:]):
                fin = max(traits[n][a:b, 0].max() for n, a, b, _ in groupes[k1])
                debut = min(traits[n][a:b, 0].min() for n, a, b, _ in groupes[k2])
                ecarts["espace" if " " in texte[k1 + 1:k2] else "colle"].append(debut - fin)
        tous = [n for v in nb.values() for n in v]
        return Modele({
            "nb": {c: np.bincount(np.minimum(v, 8), minlength=9).tolist() for c, v in nb.items()},
            "nb_tous": np.bincount(np.minimum(tous, 8), minlength=9).tolist(),
            "largeur": {c: [float(np.median(v)), float(np.median(np.abs(np.array(v) - np.median(v))) * 1.48 + 0.05)] for c, v in larg.items() if len(v) >= 5},
            "ecart": {g: [float(np.median(v)), float(np.median(np.abs(np.array(v) - np.median(v))) * 1.48 + 0.05)] for g, v in ecarts.items()},
            "coupe": {g: (a + 1) / (b + 2) for g, (a, b) in fins.items()},
        })

    def cout_nb(self, c, n):
        compte = np.array(self.d["nb"].get(c, self.d["nb_tous"]), float) + 0.5
        return -np.log(compte[min(n, 8)] / compte.sum())

    def cout_largeur(self, c, w):
        m, s = self.d["largeur"].get(c, [0.8, 0.5])
        return 0.5 * ((w - m) / s) ** 2

    def cout_ecart(self, espace, e):
        m, s = self.d["ecart"]["espace" if espace else "colle"]
        return 0.5 * ((e - m) / s) ** 2


def decouper_dp(traits, texte, modele, au_plus=8):
    """Le regroupement des morceaux en caractères (dans l'ordre du texte) le plus probable pour le modèle."""
    pieces = morceaux(traits)
    cars = [(c, i > 0 and texte[i - 1].isspace()) for i, c in enumerate(texte) if not c.isspace()]
    places = [i for i, c in enumerate(texte) if not c.isspace()]
    N, K = len(pieces), len(cars)
    gauche = np.array([traits[n][a:b, 0].min() for n, a, b, _ in pieces])
    droite = np.array([traits[n][a:b, 0].max() for n, a, b, _ in pieces])
    lever = np.array([p[3] for p in pieces])
    pc = modele.d["coupe"]
    # coût d'une frontière entre morceaux : coupure de caractère, ou non
    coupe = np.where(lever, -np.log(pc["lever"]), -np.log(pc["creux"]))
    garde = np.where(lever, -np.log(1 - pc["lever"]), -np.log(1 - pc["creux"]))
    interne = np.r_[0, np.cumsum(garde[1:])]          # somme des « non » sur [1, j)
    INF = 1e18
    dp = np.full((K + 1, N + 1), INF)
    dp[0, 0] = 0.0
    retour = np.zeros((K + 1, N + 1), int)
    for k in range(1, K + 1):
        c, espace = cars[k - 1]
        for j in range(k, N - (K - k) + 1):
            for i in range(max(k - 1, j - au_plus), j):
                if dp[k - 1, i] >= INF:
                    continue
                w = droite[i:j].max() - gauche[i:j].min()
                cout = dp[k - 1, i] + modele.cout_nb(c, j - i) + modele.cout_largeur(c, w) + (interne[j - 1] - interne[i] if j - 1 > i else 0)
                if i > 0:
                    cout += coupe[i] + modele.cout_ecart(espace, gauche[i:j].min() - droite[:i].max())
                if cout < dp[k, j]:
                    dp[k, j], retour[k, j] = cout, i
    if dp[K, N] >= INF:   # plus de caractères que de morceaux : on retombe sur la référence
        return decouper_proportionnel(traits, texte, largeurs())
    etiquette, j = np.zeros(N, int), N
    for k in range(K, 0, -1):
        i = retour[k, j]
        etiquette[i:j] = places[k - 1]
        j = i
    sortie = [np.zeros(len(t), int) for t in traits]
    for (n, a, b, _), e in zip(pieces, etiquette):
        sortie[n][a:b] = e
    return sortie


# --- note ---------------------------------------------------------------------------------------------------
def noter(methode, phrases, **reglages):
    """Part des points rangés dans le bon caractère, par personne puis en moyenne (et la pire personne)."""
    par_personne = {}
    for texte, qui, points in phrases:
        traits, vrais = phrase_brush(points)
        trouves = methode(traits, texte, **reglages)
        v, t = np.concatenate(vrais), np.concatenate(trouves)
        ok = v >= 0
        par_personne.setdefault(qui, []).append((int((v[ok] == t[ok]).sum()), int(ok.sum())))
    notes = {q: sum(a for a, _ in l) / max(1, sum(b for _, b in l)) for q, l in par_personne.items()}
    return {"moyenne": float(np.mean(list(notes.values()))), "pire": float(min(notes.values())), "personnes": len(notes)}


def echantillon(phrases, par_personne, graine=0):
    r, groupes = np.random.default_rng(graine), {}
    for x in phrases:
        groupes.setdefault(x[1], []).append(x)
    return [g[i] for g in groupes.values() for i in r.permutation(len(g))[:par_personne]]


if __name__ == "__main__":
    from ecriture.brush import lire
    toutes = [x for x in lire() if x[0].strip()]
    reglage, test = personnes(toutes, 0), personnes(toutes, 1)
    if "--largeurs" in sys.argv or not FICHIER_LARGEURS.exists():
        FICHIER_LARGEURS.write_text(json.dumps(apprendre_largeurs(echantillon(reglage, 40)), ensure_ascii=False), "utf-8")
    larg = largeurs()
    essai = echantillon(test, 10)
    print("référence, largeurs proportionnelles :", noter(decouper_proportionnel, essai, larg=larg), flush=True)
    modele = Modele.apprendre(echantillon(reglage, 20))
    FICHIER_LARGEURS.with_name("decoupe.json").write_text(json.dumps(modele.d), "utf-8")
    print("programmation dynamique, sans réseau :", noter(decouper_dp, essai, modele=modele), flush=True)

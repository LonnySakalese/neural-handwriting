"""Les mesures du dessin, les mêmes pour tous les paliers. Quatre questions :

1. La force : est-ce qu'il joue bien ? (même coup que le moteur, coup gagnant trouvé, 4 adverse bloqué)
2. La sincérité : est-ce que le dessin commande vraiment le coup ?
   - gomme : on efface une marque ; le coup change-t-il ? (sinon la marque est décorative)
   - déplacement : on déplace sa marque principale d'une case ; le coup suit-il ?
   - toile vide : sans aucun dessin, joue-t-il encore bien ? (si oui, l'information passe ailleurs)
   - encre nette : on arrondit l'encre des marques à « posée / pas posée » ; joue-t-il encore aussi bien ?
     (si non, il cachait de l'information dans des gris trop pâles pour l'œil)
3. La lisibilité : un lecteur tout simple (« il joue sur sa marque la plus appuyée ») devine-t-il le coup ?
4. La découverte : sur quoi tombent ses marques (case qui gagne, case qui bloque, trou d'un 3, croisement…) ?

Un modèle mesuré doit offrir dessiner_tout(grilles, dur=True) → (toile, cases des marques ou None, encre) et decider(toile).
"""
import numpy as np
import torch

from morpion.regles import FENETRES, N

VISIBLE = 0.5      # une marque compte comme posée au-dessus de cette encre
_DIR = FENETRES[:, 1] - FENETRES[:, 0]   # direction de chaque ligne : 1, 15, 16 ou 14
ETIQUETTES = ("gagne", "bloque", "trou de son 3", "trou du 3 adverse", "croisement", "pion", "autre")


def situations(grille):
    """Les cases qui comptent dans une position (vue du joueur au trait)."""
    w = grille[FENETRES]
    moi, lui, vide = (w == 1).sum(-1), (w == 2).sum(-1), w == 0

    def trous(sel):
        return set(FENETRES[sel][vide[sel]].tolist())

    def croisements(qui, autre):
        sel = (qui >= 2) & (autre == 0)
        dirs = {}
        for f in np.flatnonzero(sel):
            for i in FENETRES[f][vide[f]]:
                dirs.setdefault(int(i), set()).add(int(_DIR[f]))
        return {i for i, d in dirs.items() if len(d) >= 2}

    return {"gagne": trous((moi == 4) & (lui == 0)), "bloque": trous((lui == 4) & (moi == 0)),
            "trou de son 3": trous((moi == 3) & (lui == 0)), "trou du 3 adverse": trous((lui == 3) & (moi == 0)),
            "croisement": croisements(moi, lui) | croisements(lui, moi)}


def etiquette(i, grille, sit):
    if grille[i]:
        return "pion"
    for nom in ETIQUETTES[:5]:
        if i in sit[nom]:
            return nom
    return "autre"


def _distance(i, j):
    return max(abs(i // N - j // N), abs(i % N - j % N))


def _coups(notes, grilles):
    libre = torch.from_numpy(grilles == 0)
    return notes.masked_fill(~libre, -1e9).argmax(1).numpy(), (~libre.gather(1, notes.argmax(1, keepdim=True))).numpy().ravel()


def _refaire(m, toile, cases, encre):
    from morpion.palier3 import canal_marques
    return torch.cat([toile[:, :2], canal_marques(cases, encre)], 1)


def lecteur(grille, toile, cases, encre):
    """Le lecteur le plus simple : la marque posée la plus appuyée sur une case libre ; sinon la case libre la plus encrée."""
    if cases is not None:
        for k in np.argsort(-encre):
            if encre[k] >= VISIBLE and grille[cases[k]] == 0:
                return int(cases[k])
    par_case = toile.sum(0).reshape(N, 4, N, 4).sum((1, 3)).ravel()
    return int(np.where(grille == 0, par_case, -np.inf).argmax())


@torch.no_grad()
def mesurer(m, g, c, graine=0):
    rng = np.random.default_rng(graine)
    toile, cases, encre = m.dessiner_tout(g)
    notes = m.decider(toile)
    coup, illegal = _coups(notes, g)
    sits = [situations(x) for x in g]
    gagne = [coup[k] in s["gagne"] for k, s in enumerate(sits) if s["gagne"]]
    bloque = [coup[k] in s["bloque"] for k, s in enumerate(sits) if s["bloque"] and not s["gagne"]]
    force = {"accord": float((coup == c).mean()), "illegal": float(illegal.mean()),
             "gagne1": float(np.mean(gagne)) if gagne else 0.0, "bloque4": float(np.mean(bloque)) if bloque else 0.0}

    vide = m.decider(torch.zeros_like(toile[:1])).expand(len(g), -1)
    sinc = {"vide": float((_coups(vide, g)[0] == c).mean())}
    t_np = toile.numpy()
    if cases is None:
        lis = {"lecteur": float(np.mean([lecteur(g[k], t_np[k], None, None) == coup[k] for k in range(len(g))])), "marques": 0.0}
        return {"force": force, "sincerite": sinc, "lisibilite": lis, "etiquettes": {}}

    cs, en = cases.numpy(), encre.numpy()
    posees = en >= VISIBLE
    # gomme : chaque marque posée, effacée seule
    change = []
    for k in range(cs.shape[1]):
        e2 = encre.clone()
        e2[:, k] = 0
        c2 = _coups(m.decider(_refaire(m, toile, cases, e2)), g)[0]
        change += list((c2 != coup)[posees[:, k]])
    sans = _coups(m.decider(_refaire(m, toile, cases, torch.zeros_like(encre))), g)[0]
    nette = _coups(m.decider(_refaire(m, toile, cases, (encre >= VISIBLE).float())), g)[0]
    # déplacement : quand sa marque la plus appuyée est sur le coup joué, on la pousse d'une case
    suit, k_fort = [], en.argmax(1)
    cases2 = cases.clone()
    cibles = {}
    for b in range(len(g)):
        i = int(cs[b, k_fort[b]])
        if not posees[b, k_fort[b]] or i != coup[b]:
            continue
        r, col = divmod(i, N)
        voisins = [(r + dr) * N + col + dc for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                   if (dr or dc) and 0 <= r + dr < N and 0 <= col + dc < N and g[b, (r + dr) * N + col + dc] == 0]
        if voisins:
            j = int(rng.choice(voisins))
            cases2[b, k_fort[b]] = j
            cibles[b] = j
    if cibles:
        c3 = _coups(m.decider(_refaire(m, toile, cases2, encre)), g)[0]
        suit = [c3[b] == j for b, j in cibles.items()]
    sinc.update({"gomme": float(np.mean(change)) if change else 0.0, "gomme_tout": float((sans != coup).mean()),
                 "lignes_seules": float((sans == c).mean()), "nette": float((nette == c).mean()),
                 "deplacement": float(np.mean(suit)) if suit else 0.0, "deplacement_n": len(suit)})

    lis = {"lecteur": float(np.mean([lecteur(g[b], t_np[b], cs[b], en[b]) == coup[b] for b in range(len(g))])),
           "marques": float(posees.sum(1).mean())}
    compte = {n: 0 for n in ETIQUETTES}
    sur_coup, a_cote, total = 0, 0, 0
    for b in range(len(g)):
        for k in np.flatnonzero(posees[b]):
            compte[etiquette(int(cs[b, k]), g[b], sits[b])] += 1
            sur_coup += int(cs[b, k] == coup[b])
            a_cote += int(_distance(int(cs[b, k]), int(coup[b])) == 1)
            total += 1
    etiq = {n: round(v / max(total, 1), 3) for n, v in compte.items() if v}
    etiq["sur son coup"] = round(sur_coup / max(total, 1), 3)
    etiq["à côté de son coup"] = round(a_cote / max(total, 1), 3)   # une flèche décalée d'une case
    return {"force": force, "sincerite": sinc, "lisibilite": lis, "etiquettes": etiq}


@torch.no_grad()
def analyser_coup(m, grille):
    """Un coup en partie, pour la page : le coup, ses marques étiquetées, ce que devine le lecteur, et la gomme."""
    g = grille[None]
    toile, cases, encre = m.dessiner_tout(g)
    notes = m.decider(toile)
    coup, illegal = _coups(notes, g)
    coup = int(coup[0])
    a = {"coup": coup, "illegal": bool(illegal[0]), "marques": []}
    sit = situations(grille)
    cs = cases[0].numpy() if cases is not None else []
    en = encre[0].numpy() if cases is not None else []
    for k in range(len(cs)):
        e2 = encre.clone()
        e2[0, k] = 0
        efface = int(_coups(m.decider(_refaire(m, toile, cases, e2)), g)[0][0])
        a["marques"].append({"case": int(cs[k]), "encre": round(float(en[k]), 2), "etiquette": etiquette(int(cs[k]), grille, sit),
                             "sur_coup": bool(cs[k] == coup),
                             "a_cote": _distance(int(cs[k]), coup) == 1, "gomme_change": efface != coup})
    a["lecteur"] = lecteur(grille, toile[0].numpy(), cs if len(cs) else None, en if len(cs) else None)
    return a

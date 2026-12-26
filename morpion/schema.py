"""Le dessin, par paliers. Palier 1 : dessiner ce qu'il voit.

Le schéma d'une position, c'est l'ensemble des lignes qui comptent :
- en bleu, les fenêtres de 5 cases où le joueur au trait a 2, 3 ou 4 pions et l'adversaire aucun ;
- en rouge, les mêmes pour l'adversaire.
Chaque ligne se dessine comme un trait de la 1re à la 5e case de sa fenêtre, plus appuyé quand il y a plus de pions.
Le code calcule ce schéma exactement : c'est le corrigé. Le réseau, lui, doit le dessiner en ne voyant que la grille.

    python -m morpion.schema 12     # → morpion/modeles/schema.pt, suivi en direct dans modeles/direct_schema.json

Palier 2 (plus tard) : un décideur qui joue en ne regardant que ce schéma.
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morpion.apprendre import MODELES, Suivi, charger_parties, une_partie
from morpion.moteur import Moteur
from morpion.regles import FENETRES, N
from morpion.reseau import Joueur, en_plans, symetrie

NIVEAUX = (2, 3, 4)                 # nombre de pions dans la fenêtre
COULEURS = ("bleu", "rouge")        # bleu = joueur au trait, rouge = adversaire
LOT, PAS = 128, 1e-3
FICHIER = MODELES / "schema.pt"
FICHIER_DIRECT = MODELES / "direct_schema.json"
_FEN = torch.from_numpy(FENETRES)
POIDS = torch.tensor([3.0, 10.0, 30.0])  # les traits à 3 et 4 pions sont rares (1 fenêtre sur 2 500 pour 4) : on les compte plus


def corrige(grilles):
    """Grilles vues du joueur au trait (B, 225) → vérité (B, 572, 2 couleurs, 3 niveaux), en 0/1."""
    w = grilles[:, FENETRES]                       # (B, 572, 5)
    moi, lui = (w == 1).sum(-1), (w == 2).sum(-1)
    bleu = np.stack([(moi >= k) & (lui == 0) for k in NIVEAUX], -1)
    rouge = np.stack([(lui >= k) & (moi == 0) for k in NIVEAUX], -1)
    return np.stack([bleu, rouge], 2).astype(np.float32)


class Schematiseur(nn.Module):
    """Grille → pour chaque fenêtre, chaque couleur et chaque niveau : la probabilité de tracer ce trait."""

    def __init__(self, filtres=32, couches=4):
        super().__init__()
        l = []
        for k in range(couches):
            l += [nn.Conv2d(3 if k == 0 else filtres, filtres, 3, padding=1), nn.ReLU()]
        self.tronc = nn.Sequential(*l)
        self.trait = nn.Sequential(nn.Linear(5 * filtres, 64), nn.ReLU(), nn.Linear(64, 2 * len(NIVEAUX)))

    def forward(self, grilles):
        h = self.tronc(torch.from_numpy(en_plans(grilles)))         # (B, F, 15, 15)
        h = h.flatten(2).transpose(1, 2)                            # (B, 225, F)
        f = h[:, _FEN].flatten(2)                                   # (B, 572, 5F) : les 5 cases, dans l'ordre
        return self.trait(f).view(len(grilles), len(FENETRES), 2, len(NIVEAUX))


def examiner(m, g):
    """Pour chaque couleur et niveau : rappel (traits vrais bien dessinés) et précision (traits dessinés qui sont vrais).
    Plus la part des positions dont les menaces fortes (3 et 4 pions) sont toutes justes, sans trait en trop."""
    vp = np.zeros((2, 3)); vrais = np.zeros((2, 3)); dessines = np.zeros((2, 3)); parfaits, perte = 0, 0.0
    with torch.no_grad():
        for k in range(0, len(g), 512):
            gs = g[k:k + 512]
            logits, t = m(gs), corrige(gs)
            perte += F.binary_cross_entropy_with_logits(logits, torch.from_numpy(t), reduction="sum").item()
            d = (logits > 0).numpy()
            vp += (d & (t > 0)).sum((0, 1)); vrais += t.sum((0, 1)); dessines += d.sum((0, 1))
            parfaits += (d[..., 1:] == (t[..., 1:] > 0)).all((1, 2, 3)).sum()
    rappel, precision = vp / np.maximum(vrais, 1), vp / np.maximum(dessines, 1)
    return {"perte": perte / len(g), "parfaits": parfaits / len(g),
            "rappel": np.round(rappel, 4).tolist(), "precision": np.round(precision, 4).tolist()}


def traits_de(m, grille_vue, seuil=0.3):
    """Ce que le réseau dessine et le corrigé, pour la page : [case de départ, case d'arrivée, couleur, encre]."""
    with torch.no_grad():
        p = torch.sigmoid(m(grille_vue[None]))[0].numpy()            # (572, 2, 3)
    t = corrige(grille_vue[None])[0]

    def liste(x):
        encre = x.mean(-1)                                           # 1 niveau = 1/3 d'encre ; 4 pions = encre pleine
        f, c = np.nonzero(encre >= seuil / 3)
        return [[int(FENETRES[i, 0]), int(FENETRES[i, 4]), int(k), round(float(encre[i, k]), 2)] for i, k in zip(f, c)]
    return {"dessin": liste(p), "corrige": liste(t)}


def partie_schema(m, joueur, moteur, reseau_commence, rng):
    """Une partie du témoin contre le moteur ; à chaque coup, le schéma dessiné pour le joueur au trait."""
    from morpion.parties import vue
    from morpion.regles import vide
    coups, issue = une_partie(joueur, moteur, reseau_commence, rng)
    b, schemas = vide(), []
    for k, i in enumerate(coups):
        p = 1 + k % 2
        schemas.append(traits_de(m, vue(b, p)))   # le schéma vu par celui qui va jouer le coup k
        b[i] = p
    return coups, issue, schemas


def entrainer(passages, graine=0):
    torch.manual_seed(graine)
    torch.set_num_threads(8)
    (g, c, _), (ge, _, _) = charger_parties()
    print(f"{len(g)} positions pour apprendre, {len(ge)} pour l'examen", flush=True)
    rng, m = np.random.default_rng(graine), Schematiseur()
    opt, meilleur = torch.optim.Adam(m.parameters(), PAS), -1.0
    joueur, moteur = Joueur.charger(MODELES / "temoin.npz"), Moteur(2)
    suivi = Suivi(passages, len(g), len(ge), FICHIER_DIRECT)
    suivi.e["palier"] = 1
    suivi.maj()
    for e in range(passages):
        t0, ordre, pertes = time.time(), rng.permutation(len(g)), []
        m.train()
        for k in range(0, len(ordre) - LOT + 1, LOT):
            if k % (LOT * 20) == 0:
                suivi.maj(passage=e, avance=k / len(ordre))
            idx = ordre[k:k + LOT]
            gs, _ = symetrie(g[idx], c[idx], int(rng.integers(8)))
            perte = F.binary_cross_entropy_with_logits(m(gs), torch.from_numpy(corrige(gs)), pos_weight=POIDS)
            opt.zero_grad()
            perte.backward()
            opt.step()
            pertes.append(perte.item())
        m.eval()
        ex = examiner(m, ge)
        r, p = ex["rappel"], ex["precision"]
        print(f"passage {e + 1:2d} : perte {np.mean(pertes):.4f} | examen : positions parfaites {ex['parfaits']:.1%} | "
              f"bleu 3/4 : rappel {r[0][1]:.1%}/{r[0][2]:.1%} | rouge 3/4 : rappel {r[1][1]:.1%}/{r[1][2]:.1%} | "
              f"précision moyenne {np.mean(p):.1%} | {time.time() - t0:.0f} s", flush=True)
        if ex["parfaits"] > meilleur:
            meilleur = ex["parfaits"]
            torch.save(m.state_dict(), FICHIER)
        coups, issue, schemas = partie_schema(m, joueur, moteur, e % 2 == 0, rng)
        suivi.e["historique"].append({"passage": e + 1, "perte": float(np.mean(pertes)), **ex, "duree": time.time() - t0})
        suivi.maj(passage=e + 1, avance=0.0, partie={"passage": e + 1, "coups": coups, "issue": issue, "schemas": schemas,
                                                     "reseau_commence": e % 2 == 0, "joueurs": "témoin contre moteur (profondeur 2)"})
    suivi.maj(etat="fini")
    return m


def charger(chemin=FICHIER):
    m = Schematiseur()
    m.load_state_dict(torch.load(chemin))
    return m.eval()


if __name__ == "__main__":
    entrainer(int(sys.argv[1]) if len(sys.argv) > 1 else 12)

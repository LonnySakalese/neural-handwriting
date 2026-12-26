"""Palier 2 : jouer en ne regardant que son schéma.

Le schématiseur du palier 1 (figé, il ne change plus) dessine le schéma de la position :
chaque ligne est un trait sur une toile de 60 × 60 pixels, bleu pour celui qui va jouer, rouge pour l'adversaire,
plus foncé quand la ligne a plus de pions. Les pions eux-mêmes ne sont PAS dessinés.
Le décideur ne voit que cette toile et choisit la case. Il apprend en imitant le moteur, comme le témoin.

    python -m morpion.palier2 15      # → morpion/modeles/palier2.pt, suivi en direct dans modeles/direct_palier2.json
    python -m morpion.palier2 --match
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morpion import schema
from morpion.apprendre import MODELES, Suivi, charger_parties, match
from morpion.dessin import PX, TOILE, rendre
from morpion.moteur import Moteur
from morpion.regles import FENETRES, N
from morpion.reseau import symetrie

LOT, PAS = 128, 1e-3
FICHIER = MODELES / "palier2.pt"
FICHIER_DIRECT = MODELES / "direct_palier2.json"


def _tampons():
    """Le trait de chaque ligne, dessiné une fois pour toutes : (572, 3600). Une toile = somme des tampons × encre."""
    cx = (FENETRES % N + 0.5) * PX
    cy = (FENETRES // N + 0.5) * PX
    traits = torch.tensor(np.stack([cx[:, 0], cy[:, 0], cx[:, 4], cy[:, 4], np.ones(len(FENETRES))], 1),
                          dtype=torch.float32)[:, None]
    return rendre(traits).view(len(FENETRES), -1)


TAMPONS = _tampons()


def toile(encre):
    """Encre des lignes (B, 572, 2 couleurs) → toile (B, 2, 60, 60). Deux traits qui se croisent foncent, sans dépasser 1."""
    t = torch.einsum("bfc,fp->bcp", encre, TAMPONS)
    return (1 - torch.exp(-2 * t)).view(-1, 2, TOILE, TOILE)


class Decideur(nn.Module):
    """Toile seule → une note par case (B, 225). Il ne voit jamais la grille."""

    def __init__(self, filtres=48, couches=4, canaux=2):
        super().__init__()
        self.lire = nn.Conv2d(canaux, filtres, PX, stride=PX)      # un carré de 4 × 4 pixels par case
        l = []
        for _ in range(couches):
            l += [nn.Conv2d(filtres, filtres, 3, padding=1), nn.ReLU()]
        self.tronc = nn.Sequential(*l)
        self.note = nn.Conv2d(filtres, 1, 1)

    def forward(self, t):
        return self.note(self.tronc(F.relu(self.lire(t)))).flatten(1)


class Joueur2(nn.Module):
    """Schématiseur figé + décideur. Le seul chemin de la grille à la décision passe par la toile."""

    def __init__(self, schematiseur):
        super().__init__()
        self.voir = schematiseur.eval()
        for p in self.voir.parameters():
            p.requires_grad_(False)
        self.decider = Decideur()
        self.journal = None

    def dessiner(self, grilles):
        with torch.no_grad():
            return toile(torch.sigmoid(self.voir(grilles)).mean(-1))   # encre = moyenne des 3 niveaux

    def forward(self, grilles):
        return self.decider(self.dessiner(grilles))

    def dessiner_tout(self, grilles, dur=True):
        """Interface commune des mesures : (toile, cases des marques libres, encre des marques). Ici, pas de marques libres."""
        return self.dessiner(grilles), None, None

    @torch.no_grad()
    def choisir(self, grille_vue):
        notes = self(grille_vue[None])[0].numpy()
        premier = int(notes.argmax())
        if self.journal is not None:
            self.journal.append(bool(grille_vue[premier]))
        return int(np.where(grille_vue == 0, notes, -np.inf).argmax()), 0.0


def examiner(m, g, c):
    perte, accord, illegal = 0.0, 0, 0
    with torch.no_grad():
        for k in range(0, len(c), 512):
            notes, cs = m(g[k:k + 512]), torch.from_numpy(c[k:k + 512])
            libre = torch.from_numpy(g[k:k + 512] == 0)
            perte += F.cross_entropy(notes, cs, reduction="sum").item()
            accord += (notes.masked_fill(~libre, -1e9).argmax(1) == cs).sum().item()
            illegal += (~libre.gather(1, notes.argmax(1, keepdim=True))).sum().item()
    return perte / len(c), accord / len(c), illegal / len(c)


def entrainer(passages, graine=0):
    torch.manual_seed(graine)
    torch.set_num_threads(8)
    (g, c, _), (ge, ce, _) = charger_parties()
    print(f"{len(c)} positions pour apprendre, {len(ce)} pour l'examen", flush=True)
    rng, m = np.random.default_rng(graine), Joueur2(schema.charger())
    opt, meilleur = torch.optim.Adam(m.decider.parameters(), PAS), -1.0
    suivi, moteur_demo = Suivi(passages, len(c), len(ce), FICHIER_DIRECT), Moteur(2)
    suivi.e["palier"] = 2
    suivi.maj()
    for e in range(passages):
        t0, ordre, pertes = time.time(), rng.permutation(len(c)), []
        m.decider.train()
        for k in range(0, len(ordre) - LOT + 1, LOT):
            if k % (LOT * 20) == 0:
                suivi.maj(passage=e, avance=k / len(ordre))
            idx = ordre[k:k + LOT]
            gs, cs = symetrie(g[idx], c[idx], int(rng.integers(8)))
            perte = F.cross_entropy(m(gs), torch.from_numpy(cs))
            opt.zero_grad()
            perte.backward()
            opt.step()
            pertes.append(perte.item())
        m.decider.eval()
        lp, accord, illegal = examiner(m, ge, ce)
        print(f"passage {e + 1:2d} : perte coup {np.mean(pertes):.3f} | examen : coup {lp:.3f}, même coup que le moteur {accord:.1%}, "
              f"premier choix sur une case prise {illegal:.1%} | {time.time() - t0:.0f} s", flush=True)
        if accord > meilleur:
            meilleur = accord
            torch.save(m.decider.state_dict(), FICHIER)
        m.journal = []
        coups, issue, schemas = schema.partie_schema(m.voir, m, moteur_demo, e % 2 == 0, rng)
        illegaux, m.journal = m.journal, None
        suivi.e["historique"].append({"passage": e + 1, "perte_coup": float(np.mean(pertes)), "examen_coup": lp, "accord": accord,
                                      "illegal": illegal, "duree": time.time() - t0})
        suivi.maj(passage=e + 1, avance=0.0, partie={"passage": e + 1, "coups": coups, "issue": issue, "schemas": schemas,
                                                     "illegaux": illegaux, "reseau_commence": e % 2 == 0,
                                                     "joueurs": "décideur (ne voit que le schéma) contre moteur (profondeur 2)"})
    suivi.maj(etat="match")
    m = charger()
    for prof in (2, 3):
        suivi.e["matchs"][str(prof)] = match(m, prof, 20, graine=prof)
        print(f"Match contre le moteur, profondeur {prof} :", suivi.e["matchs"][str(prof)], flush=True)
        suivi.maj()
    suivi.maj(etat="fini")
    return m


def charger(chemin=FICHIER):
    m = Joueur2(schema.charger())
    m.decider.load_state_dict(torch.load(chemin))
    m.decider.eval()
    return m


if __name__ == "__main__":
    if "--match" in sys.argv:
        m = charger()
        for prof in (2, 3):
            print(f"Match contre le moteur, profondeur {prof} :", match(m, prof, 20, graine=prof), flush=True)
    else:
        entrainer(int(sys.argv[1]) if len(sys.argv) > 1 else 15)

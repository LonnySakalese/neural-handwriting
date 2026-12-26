"""Étape 2 : décider seulement à partir de son propre dessin.

Deux parties, et un seul passage entre elles : la toile.
- Le Dessinateur voit la grille et trace quelques traits (des segments à l'encre plus ou moins forte).
- Le Décideur ne voit QUE la toile (60 × 60 pixels, 4 par case) et choisit la case à jouer.
Ce que le Décideur sait de la partie, il l'a appris du dessin : la décision est fidèle au dessin par construction.
Tout s'apprend ensemble, en imitant le moteur, comme le témoin de l'étape 1.

    python -m morpion.dessin 20        # → morpion/modeles/dessin.pt, suivi en direct dans modeles/direct_dessin.json
    python -m morpion.dessin --match   # le réseau enregistré contre le moteur, profondeurs 2 et 3

Le dessin n'est pas encore tracé par la plume de l'écriture : c'est l'étape 3.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morpion.apprendre import MODELES, Suivi, charger_parties, une_partie, match
from morpion.moteur import Moteur
from morpion.regles import N
from morpion.reseau import en_plans, symetrie

TRAITS, PX, SIGMA = 8, 4, 1.0          # 8 traits ; 4 pixels par case ; épaisseur du trait (pixels)
TOILE = N * PX
LOT, PAS, PRIX_ENCRE = 128, 1e-3, 0.01  # PRIX_ENCRE : petite pénalité pour ne pas tout noircir
FICHIER = MODELES / "dessin.pt"
FICHIER_DIRECT = MODELES / "direct_dessin.json"

_case = torch.arange(N * N)
_CX = ((_case % N).float() + 0.5) * PX   # centre de chaque case, en pixels
_CY = ((_case // N).float() + 0.5) * PX
_p = torch.arange(TOILE).float() + 0.5
_PY, _PX = torch.meshgrid(_p, _p, indexing="ij")
_PIX = torch.stack([_PX.ravel(), _PY.ravel()], 1)  # (3600, 2) : x, y de chaque pixel


def tronc(entree, filtres, couches):
    l = []
    for k in range(couches):
        l += [nn.Conv2d(entree if k == 0 else filtres, filtres, 3, padding=1), nn.ReLU()]
    return nn.Sequential(*l)


class Dessinateur(nn.Module):
    """Grille → traits (B, TRAITS, 5) : x0, y0, x1, y1 en pixels, et l'encre entre 0 et 1."""

    def __init__(self, filtres=32, couches=4, traits=TRAITS):
        super().__init__()
        self.t = traits
        self.tronc = tronc(3, filtres, couches)
        self.bouts = nn.Conv2d(filtres, 2 * traits, 1)  # pour chaque bout de trait : une carte des 225 cases
        self.encre = nn.Linear(filtres, traits)

    def forward(self, x):
        h = self.tronc(x)
        p = F.softmax(self.bouts(h).flatten(2), -1)     # (B, 2T, 225) : où poser chaque bout
        X, Y = p @ _CX, p @ _CY                         # position moyenne : un point qui peut glisser entre les cases
        e = torch.sigmoid(self.encre(h.mean((2, 3))))
        T = self.t
        return torch.stack([X[:, :T], Y[:, :T], X[:, T:], Y[:, T:], e], -1)


def rendre(traits):
    """Traits (B, T, 5) → toile (B, 1, 60, 60) : chaque pixel noircit selon sa distance au segment."""
    a, b, e = traits[..., 0:2], traits[..., 2:4], traits[..., 4]
    ab = b - a                                                         # (B,T,2)
    ap = _PIX[None, None] - a[:, :, None]                              # (B,T,P,2)
    t = ((ap * ab[:, :, None]).sum(-1) / ((ab * ab).sum(-1, keepdim=True) + 1e-6)).clamp(0, 1)
    d2 = ((ap - t[..., None] * ab[:, :, None]) ** 2).sum(-1)           # distance² au segment
    i = e[..., None] * torch.exp(-d2 / (2 * SIGMA ** 2))               # (B,T,P)
    toile = 1 - torch.prod(1 - i, 1)                                   # les traits se superposent comme de l'encre
    return toile.view(-1, 1, TOILE, TOILE)


class Decideur(nn.Module):
    """Toile seule → une note par case (B, 225). Il ne voit jamais la grille."""

    def __init__(self, filtres=32, couches=3):
        super().__init__()
        self.lire = nn.Conv2d(1, filtres, PX, stride=PX)   # 60 × 60 → 15 × 15 : un carré de 4 × 4 pixels par case
        self.tronc = tronc(filtres, filtres, couches)
        self.note = nn.Conv2d(filtres, 1, 1)

    def forward(self, toile):
        return self.note(self.tronc(F.relu(self.lire(toile)))).flatten(1)


class Penseur(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = Dessinateur(), Decideur()
        self.journal = None   # si c'est une liste, on y garde chaque dessin fait en partie

    def forward(self, grilles):
        x = torch.from_numpy(en_plans(grilles))
        traits = self.a(x)
        toile = rendre(traits)
        return self.b(toile), traits, toile

    @torch.no_grad()
    def choisir(self, grille_vue):
        """Interface du témoin : (case, 0). Le Décideur classe les cases ; on joue sa meilleure case libre."""
        notes, traits, _ = self(grille_vue[None])
        notes = notes[0].numpy()
        premier = int(notes.argmax())
        i = int(np.where(grille_vue == 0, notes, -np.inf).argmax())
        if self.journal is not None:
            self.journal.append({"traits": np.round(traits[0].numpy(), 2).tolist(), "illegal": bool(grille_vue[premier])})
        return i, 0.0


def examiner(m, g, c):
    with torch.no_grad():
        pertes, accords, illegaux, encres = [], [], [], []
        for k in range(0, len(c), 512):
            notes, traits, toile = m(g[k:k + 512])
            cs = torch.from_numpy(c[k:k + 512])
            pertes.append(F.cross_entropy(notes, cs, reduction="sum").item())
            libre = torch.from_numpy(g[k:k + 512] == 0)
            accords.append((notes.masked_fill(~libre, -1e9).argmax(1) == cs).sum().item())
            illegaux.append((~libre.gather(1, notes.argmax(1, keepdim=True))).sum().item())
            encres.append(toile.mean((1, 2, 3)).sum().item())
    n = len(c)
    return sum(pertes) / n, sum(accords) / n, sum(illegaux) / n, sum(encres) / n


def partie_dessinee(m, moteur, reseau_commence, rng):
    m.journal = []
    coups, issue = une_partie(m, moteur, reseau_commence, rng)
    dessins, m.journal = m.journal, None
    return coups, issue, dessins


def entrainer(passages, graine=0):
    torch.manual_seed(graine)
    torch.set_num_threads(8)
    (g, c, r), (ge, ce, _) = charger_parties()
    print(f"{len(c)} positions pour apprendre, {len(ce)} pour l'examen", flush=True)
    rng, m = np.random.default_rng(graine), Penseur()
    opt, meilleur = torch.optim.Adam(m.parameters(), PAS), -1.0
    suivi, moteur_demo = Suivi(passages, len(c), len(ce), FICHIER_DIRECT), Moteur(2)
    suivi.e["dessin"] = True
    suivi.maj()
    for e in range(passages):
        t0, ordre, pertes = time.time(), rng.permutation(len(c)), []
        m.train()
        for k in range(0, len(ordre) - LOT + 1, LOT):
            if k % (LOT * 20) == 0:
                suivi.maj(passage=e, avance=k / len(ordre))
            idx = ordre[k:k + LOT]
            gs, cs = symetrie(g[idx], c[idx], int(rng.integers(8)))
            notes, traits, toile = m(gs)
            l_coup = F.cross_entropy(notes, torch.from_numpy(cs))
            perte = l_coup + PRIX_ENCRE * traits[..., 4].mean()
            opt.zero_grad()
            perte.backward()
            opt.step()
            pertes.append(l_coup.item())
        m.eval()
        lp, accord, illegal, encre = examiner(m, ge, ce)
        print(f"passage {e + 1:2d} : perte coup {np.mean(pertes):.3f} | examen : coup {lp:.3f}, même coup que le moteur "
              f"{accord:.1%}, premier choix sur une case prise {illegal:.1%}, encre {encre:.1%} | {time.time() - t0:.0f} s", flush=True)
        if accord > meilleur:
            meilleur = accord
            torch.save(m.state_dict(), FICHIER)
        coups, issue, dessins = partie_dessinee(m, moteur_demo, e % 2 == 0, rng)
        suivi.e["historique"].append({"passage": e + 1, "perte_coup": float(np.mean(pertes)), "examen_coup": lp, "accord": accord,
                                      "illegal": illegal, "encre": encre, "duree": time.time() - t0})
        suivi.maj(passage=e + 1, avance=0.0, partie={"passage": e + 1, "coups": coups, "issue": issue, "dessins": dessins,
                                                     "reseau_commence": e % 2 == 0, "joueurs": "réseau dessinateur contre moteur (profondeur 2)"})
    suivi.maj(etat="match")
    m = charger()
    for prof in (2, 3):
        suivi.e["matchs"][str(prof)] = match(m, prof, 20, graine=prof)
        print(f"Match contre le moteur, profondeur {prof} :", suivi.e["matchs"][str(prof)], flush=True)
        suivi.maj()
    suivi.maj(etat="fini")
    return m


def charger(chemin=FICHIER):
    m = Penseur()
    m.load_state_dict(torch.load(chemin))
    return m.eval()


if __name__ == "__main__":
    if "--match" in sys.argv:
        m = charger()
        for prof in (2, 3):
            print(f"Match contre le moteur, profondeur {prof} :", match(m, prof, 20, graine=prof), flush=True)
    else:
        entrainer(int(sys.argv[1]) if len(sys.argv) > 1 else 20)

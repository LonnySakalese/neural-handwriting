"""Palier 3 : ses marques libres. Le schéma des lignes ne suffit pas pour bien jouer (palier 2) : on lui donne en plus
quelques marques que personne ne corrige. Son seul but est de jouer le bon coup ; on regarde ce qu'il invente.

La toile a 3 couleurs :
- bleu et rouge : les lignes du palier 1 (schématiseur figé, corrigé par le code) ;
- vert : ses MARQUES LIBRES, 3 points posés chacun sur une case.
Le marqueur voit la grille et pose les points ; le décideur ne voit que la toile.

    python -m morpion.palier3 15      # → morpion/modeles/palier3.pt, suivi en direct dans modeles/direct_palier3.json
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
from morpion.palier2 import Decideur, toile as toile_lignes
from morpion.regles import N
from morpion.reseau import en_plans, symetrie

MARQUES, LOT, PAS, PRIX_ENCRE = 3, 128, 1e-3, 0.0
ENCRE_LIBRE = False   # essai 1 : encre libre + prix de l'encre → il a cessé de marquer dès le 1er passage (encre ≈ 0).
                      # Donc ses 3 marques sont toujours posées, pleine encre : il ne choisit que leur place.
FICHIER = MODELES / "palier3.pt"
FICHIER_DIRECT = MODELES / "direct_palier3.json"


def _points():
    """Le point de chaque case, dessiné une fois pour toutes : (225, 3600)."""
    i = np.arange(N * N)
    x, y = (i % N + 0.5) * PX, (i // N + 0.5) * PX
    traits = torch.tensor(np.stack([x, y, x, y, np.ones(N * N)], 1), dtype=torch.float32)[:, None]
    return rendre(traits).view(N * N, -1)


POINTS = _points()


def canal_marques(cases, encre):
    """Cases (B, K) et encre (B, K) → le canal vert (B, 1, 60, 60)."""
    un = F.one_hot(cases, N * N).float() if cases.dtype == torch.int64 else cases
    t = torch.einsum("bk,bkc,cp->bp", encre, un, POINTS)
    return (1 - torch.exp(-2 * t)).view(-1, 1, TOILE, TOILE)


class Marqueur(nn.Module):
    """Grille → K marques : pour chacune, une case et une encre entre 0 et 1."""

    def __init__(self, filtres=32, couches=4, marques=MARQUES):
        super().__init__()
        l = []
        for k in range(couches):
            l += [nn.Conv2d(3 if k == 0 else filtres, filtres, 3, padding=1), nn.ReLU()]
        self.tronc, self.k = nn.Sequential(*l), marques
        self.ou = nn.Conv2d(filtres, marques, 1)
        self.encre = nn.Linear(filtres, marques)

    def forward(self, grilles):
        h = self.tronc(torch.from_numpy(en_plans(grilles)))
        encre = torch.sigmoid(self.encre(h.mean((2, 3)))) if ENCRE_LIBRE else torch.ones(len(grilles), self.k)
        return self.ou(h).flatten(2), encre   # (B, K, 225), (B, K)


class Joueur3(nn.Module):
    def __init__(self, schematiseur):
        super().__init__()
        self.voir = schematiseur.eval()
        for p in self.voir.parameters():
            p.requires_grad_(False)
        self.marquer, self.decider = Marqueur(), Decideur(canaux=3)
        self.journal = None

    def dessiner_tout(self, grilles, dur=True):
        """(toile (B,3,60,60), cases des marques (B,K) ou None à l'entraînement, encre (B,K)).
        À l'entraînement, chaque marque est tirée au sort selon les notes du marqueur, en restant une vraie case
        (astuce « Gumbel » : le choix est net, mais le réseau apprend quand même où il aurait mieux fallu la poser)."""
        with torch.no_grad():
            lignes = toile_lignes(torch.sigmoid(self.voir(grilles)).mean(-1))
        notes, encre = self.marquer(grilles)
        if dur:
            cases = notes.argmax(-1)
            vert = canal_marques(cases, encre)
        else:
            cases = None
            vert = canal_marques(F.gumbel_softmax(notes, tau=1.0, hard=True), encre)
        return torch.cat([lignes, vert], 1), cases, encre

    def forward(self, grilles, dur=True):
        t, _, encre = self.dessiner_tout(grilles, dur)
        return self.decider(t), encre

    @torch.no_grad()
    def choisir(self, grille_vue):
        from morpion.mesures import analyser_coup
        a = analyser_coup(self, grille_vue)
        if self.journal is not None:
            self.journal.append(a)
        return a["coup"], 0.0


def entrainer(passages, graine=0):
    from morpion.mesures import mesurer
    torch.manual_seed(graine)
    torch.set_num_threads(8)
    (g, c, _), (ge, ce, _) = charger_parties()
    print(f"{len(c)} positions pour apprendre, {len(ce)} pour l'examen", flush=True)
    rng, m = np.random.default_rng(graine), Joueur3(schema.charger())
    params = list(m.marquer.parameters()) + list(m.decider.parameters())
    opt, meilleur = torch.optim.Adam(params, PAS), -1.0
    suivi, moteur_demo = Suivi(passages, len(c), len(ce), FICHIER_DIRECT), Moteur(2)
    suivi.e["palier"] = 3
    suivi.maj()
    for e in range(passages):
        t0, ordre, pertes = time.time(), rng.permutation(len(c)), []
        m.train()
        for k in range(0, len(ordre) - LOT + 1, LOT):
            if k % (LOT * 20) == 0:
                suivi.maj(passage=e, avance=k / len(ordre))
            idx = ordre[k:k + LOT]
            gs, cs = symetrie(g[idx], c[idx], int(rng.integers(8)))
            notes, encre = m(gs, dur=False)
            l_coup = F.cross_entropy(notes, torch.from_numpy(cs))
            perte = l_coup + PRIX_ENCRE * encre.mean()   # un peu d'encre coûte : il ne marque que ce qui sert
            opt.zero_grad()
            perte.backward()
            opt.step()
            pertes.append(l_coup.item())
        m.eval()
        mes = mesurer(m, ge[:800], ce[:800])
        f, s, l = mes["force"], mes["sincerite"], mes["lisibilite"]
        print(f"passage {e + 1:2d} : perte {np.mean(pertes):.3f} | même coup {f['accord']:.1%}, gagne en 1 {f['gagne1']:.0%}, "
              f"bloque {f['bloque4']:.0%} | gomme {s['gomme']:.0%}, toile vide {s['vide']:.1%}, encre nette {s['nette']:.1%} | "
              f"lecteur {l['lecteur']:.0%}, marques/coup {l['marques']:.1f} | {mes['etiquettes']} | {time.time() - t0:.0f} s", flush=True)
        if f["accord"] > meilleur:
            meilleur = f["accord"]
            torch.save({"marquer": m.marquer.state_dict(), "decider": m.decider.state_dict()}, FICHIER)
        m.journal = []
        coups, issue, schemas = schema.partie_schema(m.voir, m, moteur_demo, e % 2 == 0, rng)
        analyses, m.journal = m.journal, None
        suivi.e["historique"].append({"passage": e + 1, "perte_coup": float(np.mean(pertes)), "duree": time.time() - t0, **mes})
        suivi.maj(passage=e + 1, avance=0.0, partie={"passage": e + 1, "coups": coups, "issue": issue, "schemas": schemas,
                                                     "analyses": analyses, "reseau_commence": e % 2 == 0,
                                                     "joueurs": "marqueur + décideur contre moteur (profondeur 2)"})
    suivi.maj(etat="match")
    m = charger()
    for prof in (2, 3):
        suivi.e["matchs"][str(prof)] = match(m, prof, 20, graine=prof)
        print(f"Match contre le moteur, profondeur {prof} :", suivi.e["matchs"][str(prof)], flush=True)
        suivi.maj()
    suivi.maj(etat="fini")
    return m


def charger(chemin=FICHIER):
    m = Joueur3(schema.charger())
    d = torch.load(chemin)
    m.marquer.load_state_dict(d["marquer"])
    m.decider.load_state_dict(d["decider"])
    return m.eval()


if __name__ == "__main__":
    if "--match" in sys.argv:
        m = charger()
        for prof in (2, 3):
            print(f"Match contre le moteur, profondeur {prof} :", match(m, prof, 20, graine=prof), flush=True)
    else:
        entrainer(int(sys.argv[1]) if len(sys.argv) > 1 else 15)

"""Palier 3 : ses marques libres. Le schéma des lignes ne suffit pas pour bien jouer (palier 2) : on lui donne en plus
quelques marques que personne ne corrige. Son seul but est de jouer le bon coup ; on regarde ce qu'il invente.

La toile a 3 couleurs :
- bleu et rouge : les lignes du palier 1 (schématiseur figé, corrigé par le code) ;
- vert : ses MARQUES LIBRES, 3 points posés chacun sur une case.
Le marqueur voit la grille et pose les points ; le décideur ne voit que la toile.

    python -m morpion.palier3 15          # → morpion/modeles/palier3.pt, suivi en direct dans modeles/direct_palier3.json
    python -m morpion.palier3 15 --flou   # piste 1 : marques floues puis nettes → palier3_flou.pt, direct_palier3_flou.json
    python -m morpion.palier3 15 --flou --sans-fleche   # + flèche interdite → palier3_flou_sans_fleche.pt (fuite : fiche M6)
    python -m morpion.palier3 15 --flou --penalite      # + flèche pénalisée, rien d'effacé → palier3_flou_penalite.pt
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
FICHIER_FLOU = MODELES / "palier3_flou.pt"                 # piste 1 : marques floues puis nettes
FICHIER_DIRECT_FLOU = MODELES / "direct_palier3_flou.json"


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

    def dessiner_tout(self, grilles, dur=True, flou=None, interdit=None):
        """(toile (B,3,60,60), cases des marques (B,K) ou None à l'entraînement, encre (B,K)).
        À l'entraînement, chaque marque est tirée au sort selon les notes du marqueur, en restant une vraie case
        (astuce « Gumbel » : le choix est net, mais le réseau apprend quand même où il aurait mieux fallu la poser).
        Avec `flou` (piste 1) : chaque marque est une tache étalée sur les cases selon ses notes ; plus `flou` est petit,
        plus la tache se resserre sur une seule case. En match et aux mesures, les marques sont toujours nettes.
        Avec `interdit` (cases (B,), à l'entraînement) : ce qui tombe sur cette case est effacé avant que le décideur le voie."""
        with torch.no_grad():
            lignes = toile_lignes(torch.sigmoid(self.voir(grilles)).mean(-1))
        notes, encre = self.marquer(grilles)
        if dur:
            cases = notes.argmax(-1)
            vert = canal_marques(cases, encre)
        else:
            cases = None
            poids = F.softmax(notes / flou, -1) if flou else F.gumbel_softmax(notes, tau=1.0, hard=True)
            if interdit is not None:
                poids = poids * (1 - F.one_hot(torch.as_tensor(interdit), N * N).float())[:, None, :]
            vert = canal_marques(poids, encre)
        return torch.cat([lignes, vert], 1), cases, encre

    def forward(self, grilles, dur=True, flou=None, interdit=None):
        t, _, encre = self.dessiner_tout(grilles, dur, flou, interdit)
        return self.decider(t), encre

    @torch.no_grad()
    def choisir(self, grille_vue):
        from morpion.mesures import analyser_coup
        a = analyser_coup(self, grille_vue)
        if self.journal is not None:
            self.journal.append(a)
        return a["coup"], 0.0


def flou_du_passage(e, passages):
    """Piste 1 : les 2/3 des passages en taches floues, de 1 à 0,05 ; le dernier tiers en marques nettes (None)."""
    n = max(2, round(passages * 2 / 3))
    return 1.0 * 0.05 ** (e / (n - 1)) if e < n else None


_i = np.arange(N * N)
ZONE = torch.tensor((np.maximum(abs(_i[:, None] // N - _i[None] // N), abs(_i[:, None] % N - _i[None] % N)) <= 1).astype(np.float32))
PRIX_FLECHE = 1.0   # la case du coup et ses 8 voisines : marquer là coûte (flèche et flèche décalée)


def fichiers(flou=False, sans_fleche=False, penalite=False):
    nom = "palier3" + ("_flou" if flou else "") + ("_sans_fleche" if sans_fleche else "") + ("_penalite" if penalite else "")
    return MODELES / f"{nom}.pt", MODELES / f"direct_{nom}.json"


def entrainer(passages, graine=0, flou=False, sans_fleche=False, penalite=False):
    """sans_fleche : une marque posée sur le coup à jouer est effacée à l'entraînement ; elle ne peut plus servir
    de simple flèche « je joue ici », il doit montrer autre chose. ATTENTION : fuite, voir la fiche M6.
    penalite : rien n'est effacé ; le marqueur paie PRIX_FLECHE × la part de ses marques posée sur le coup ou à côté.
    Le décideur voit le dessin tel quel : aucune information tirée de la bonne réponse ne lui parvient."""
    fichier, fichier_direct = fichiers(flou, sans_fleche, penalite)
    from morpion.mesures import mesurer
    torch.manual_seed(graine)
    torch.set_num_threads(8)
    (g, c, _), (ge, ce, _) = charger_parties()
    print(f"{len(c)} positions pour apprendre, {len(ce)} pour l'examen", flush=True)
    rng, m = np.random.default_rng(graine), Joueur3(schema.charger())
    params = list(m.marquer.parameters()) + list(m.decider.parameters())
    opt, meilleur = torch.optim.Adam(params, PAS), -1.0
    suivi, moteur_demo = Suivi(passages, len(c), len(ce), fichier_direct), Moteur(2)
    suivi.e["palier"] = 3
    suivi.maj()
    for e in range(passages):
        t0, ordre, pertes = time.time(), rng.permutation(len(c)), []
        f_e = flou_du_passage(e, passages) if flou else None
        pres_coup = []
        m.train()
        for k in range(0, len(ordre) - LOT + 1, LOT):
            if k % (LOT * 20) == 0:
                suivi.maj(passage=e, avance=k / len(ordre))
            idx = ordre[k:k + LOT]
            gs, cs = symetrie(g[idx], c[idx], int(rng.integers(8)))
            notes, encre = m(gs, dur=False, flou=f_e, interdit=cs if sans_fleche else None)
            l_coup = F.cross_entropy(notes, torch.from_numpy(cs))
            perte = l_coup + PRIX_ENCRE * encre.mean()   # un peu d'encre coûte : il ne marque que ce qui sert
            if penalite:   # la part de chaque marque près du coup (case du coup et ses voisines), payée par le marqueur seul
                p = F.softmax(m.marquer(gs)[0] / (f_e or 1.0), -1)                   # (B, K, 225)
                pres = (p * ZONE[torch.from_numpy(cs)][:, None, :]).sum(-1).mean()
                perte = perte + PRIX_FLECHE * pres
                pres_coup.append(pres.item())
            opt.zero_grad()
            perte.backward()
            opt.step()
            pertes.append(l_coup.item())
        m.eval()
        mes = mesurer(m, ge[:800], ce[:800])
        f, s, l = mes["force"], mes["sincerite"], mes["lisibilite"]
        print(f"passage {e + 1:2d} ({'flou ' + format(f_e, '.2f') if f_e else 'net'}) : perte {np.mean(pertes):.3f} | même coup {f['accord']:.1%}, gagne en 1 {f['gagne1']:.0%}, "
              f"bloque {f['bloque4']:.0%} | gomme {s['gomme']:.0%}, toile vide {s['vide']:.1%}, encre nette {s['nette']:.1%} | "
              f"lecteur {l['lecteur']:.0%}, marques/coup {l['marques']:.1f} | {mes['etiquettes']} | {time.time() - t0:.0f} s", flush=True)
        if f["accord"] > meilleur:
            meilleur = f["accord"]
            torch.save({"marquer": m.marquer.state_dict(), "decider": m.decider.state_dict()}, fichier)
        m.journal = []
        coups, issue, schemas = schema.partie_schema(m.voir, m, moteur_demo, e % 2 == 0, rng)
        analyses, m.journal = m.journal, None
        suivi.e["historique"].append({"passage": e + 1, "perte_coup": float(np.mean(pertes)), "duree": time.time() - t0, "flou": f_e,
                                      "pres_coup_entrainement": float(np.mean(pres_coup)) if pres_coup else None, **mes})
        suivi.maj(passage=e + 1, avance=0.0, partie={"passage": e + 1, "coups": coups, "issue": issue, "schemas": schemas,
                                                     "analyses": analyses, "reseau_commence": e % 2 == 0,
                                                     "joueurs": "marqueur + décideur contre moteur (profondeur 2)"})
    suivi.maj(etat="match")
    m = charger(fichier)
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
    flou, sans_fleche, penalite = "--flou" in sys.argv, "--sans-fleche" in sys.argv, "--penalite" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--match" in sys.argv:
        m = charger(fichiers(flou, sans_fleche, penalite)[0])
        for prof in (2, 3):
            print(f"Match contre le moteur, profondeur {prof} :", match(m, prof, 20, graine=prof), flush=True)
    else:
        entrainer(int(args[0]) if args else 15, flou=flou, sans_fleche=sans_fleche, penalite=penalite)

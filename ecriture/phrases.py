"""Un réseau qui écrit des phrases entières : les liaisons, les espaces et la pente viennent de lui, pas de règles.

Appris sur les phrases de BRUSH des personnes de numéro pair seulement ; celles de numéro impair restent pour le test.
BRUSH dit quelle lettre écrit chaque point : le réseau reçoit la lettre en cours et la suivante, et apprend lui-même
quand passer à la suivante. Il ne peut donc pas perdre sa place dans le texte (cause n° 1 des phrases illisibles).
Chaque personne a une empreinte de style (D_STYLE nombres) apprise avec le réseau ; pour une personne nouvelle, seule
son empreinte s'apprend, réseau figé (comme style.py).

Entraînement avec PyTorch (sur le processeur, une nuit) ; la partie lettre par lettre du projet reste en NumPy pur.

    python -m ecriture.phrases essai            # quelques minutes, pour vérifier que tout marche
    python -m ecriture.phrases entrainer        # la nuit ; reprend là où il s'était arrêté ; Ctrl+C sauve
    python -m ecriture.phrases entrainer 4      # sur 4 cœurs seulement : plus lent, le PC reste utilisable
    python -m ecriture.phrases ecrire "Bonjour" # une phrase, avec l'empreinte d'une personne d'entraînement
    python -m ecriture.phrases entrainer 4 clair  # le réseau à style « en clair » (modeles/phrases_clair.pt)

Style « en clair » : au lieu d'une empreinte inventée par le réseau, il reçoit les 7 mesures de forme de geste.py
(pente, espaces, levers de stylo…), prises sur 5 autres phrases de la même personne. Pour une personne nouvelle,
on mesure 5 de ses phrases et c'est tout : aucun apprentissage, et l'on sait exactement ce qu'il reprend d'elle.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ecriture.decoupe import phrase_brush
from ecriture.geste import FORME

DOSSIER = Path(__file__).parent
CACHE = DOSSIER / "brush" / "phrases.npz"
MODELE = DOSSIER / "modeles" / "phrases.pt"
MODELE_CLAIR = DOSSIER / "modeles" / "phrases_clair.pt"
LUES = 5                 # style en clair : phrases mesurées pour une personne

D_H, COUCHES, D_CAR, D_STYLE, NB_G = 256, 3, 32, 32, 20
EPOQUES = 50
LOT, MAX_POINTS, SAUT_MAX = 32, 600, 15.0
ECHELLE = np.array([2.5, 2.5, 1.0], np.float32)   # mouvements ramenés vers un écart-type de 1 pour le réseau


# --- données ---------------------------------------------------------------------------------------------
def sequence(traits, numeros, texte):
    """Traits normalisés -> (points [dx, dy, lever], caractère de chaque point). Les traits remis plus tard
    (points des i, barres des t) gardent le numéro du dernier caractère atteint : le texte n'avance jamais en arrière."""
    xy = np.concatenate(traits)
    lever = np.concatenate([np.r_[np.zeros(len(t) - 1), 1] for t in traits])
    k = np.concatenate(numeros).astype(int)
    for i in range(len(k)):   # points sans caractère : celui d'avant
        if k[i] < 0 or k[i] >= len(texte) or texte[k[i]].isspace():
            k[i] = k[i - 1] if i else next((j for j, c in enumerate(texte) if not c.isspace()), 0)
    k = np.maximum.accumulate(k)
    d = np.diff(np.r_[[[0.0, 0.0]], xy], axis=0).clip(-SAUT_MAX, SAUT_MAX)
    return np.c_[d, lever].astype(np.float32), k.astype(np.int16)


def preparer():
    """Toutes les phrases de BRUSH une fois pour toutes (quelques minutes), dans ecriture/brush/phrases.npz."""
    if CACHE.exists():
        return
    from ecriture.brush import lire
    pts, cars, debuts, textes, qui = [], [], [0], [], []
    for n, (texte, personne, points) in enumerate(lire()):
        if not texte.strip() or len(points) < 10:
            continue
        p, k = sequence(*phrase_brush(points), texte)
        if len(p) > MAX_POINTS:
            continue
        pts.append(p), cars.append(k), textes.append(texte), qui.append(personne)
        debuts.append(debuts[-1] + len(p))
        if n % 2000 == 0:
            print(f"  {n} phrases préparées", flush=True)
    np.savez(CACHE, points=np.vstack(pts), cars=np.concatenate(cars), debut=debuts, texte=np.array(textes), qui=qui)


def charger(parite):
    with np.load(CACHE, allow_pickle=False) as d:
        p, k, deb = d["points"], d["cars"], d["debut"]
        return [(str(t), int(q), p[a:b], k[a:b]) for t, q, a, b in zip(d["texte"], d["qui"], deb[:-1], deb[1:])
                if q % 2 == parite]


# --- réseau ----------------------------------------------------------------------------------------------
class Phrases(nn.Module):
    def __init__(self, alphabet, personnes, clair=False):
        super().__init__()
        self.alphabet, self.personnes, self.clair = alphabet, personnes, clair
        self.index = {c: i + 1 for i, c in enumerate(alphabet)}   # 0 : fin du texte ou caractère inconnu
        self.index[" "] = len(alphabet) + 1                          # l'espace : le mot se termine
        self.car = nn.Embedding(len(alphabet) + 2, D_CAR)
        if clair:   # le style vient des mesures (ramenées autour de 0 avec la moyenne et l'écart-type de l'entraînement)
            self.style = None
            self.vers_style = nn.Linear(len(FORME), D_STYLE)
            self.register_buffer("norme", torch.stack([torch.zeros(len(FORME)), torch.ones(len(FORME))]))
        else:
            self.style = nn.Embedding(len(personnes), D_STYLE)
            nn.init.normal_(self.style.weight, 0, 0.1)
        self.lstm = nn.LSTM(4 + 2 * D_CAR + D_STYLE, D_H, COUCHES, batch_first=True)
        self.sortie = nn.Linear(D_H, 6 * NB_G + 2)   # mélange de gaussiennes, lever du stylo, passer à la lettre suivante

    def codes(self, texte):
        return [self.index[" "] if c.isspace() else self.index.get(c, 0) for c in texte]

    def entrees(self, x, cour, suiv, depuis, style, etat=None):
        """Entrée d'un pas : mouvement d'avant, lettre en cours, caractère suivant (espace compris), depuis combien de
        points la lettre en cours a commencé (pour ne pas l'écrire deux fois), empreinte de la personne."""
        e = torch.cat([x, self.car(cour), self.car(suiv), depuis.unsqueeze(-1),
                       style.unsqueeze(1).expand(-1, x.shape[1], -1)], -1)
        h, etat = self.lstm(e, etat)
        return self.sortie(h), etat

    @staticmethod
    def melange(s, soin=0.0):
        pi, mx, my, lsx, lsy, rho, lever, avance = torch.split(s, [NB_G] * 6 + [1, 1], -1)
        return (torch.log_softmax(pi * (1 + soin), -1), mx, my, lsx - soin, lsy - soin, torch.tanh(rho) * 0.999,
                lever[..., 0], avance[..., 0])

    def perte(self, lot, empreinte=None):
        """Perte moyenne par point : vraisemblance du mouvement + lever + « lettre suivante » (masque sur le remplissage).
        `empreinte` : une empreinte donnée (personne nouvelle) au lieu de celles apprises."""
        x, cible, cour, suiv, depuis, avance, style, masque = lot
        if empreinte is not None:
            style = empreinte.view(1, -1).expand(len(x), -1)
        else:
            style = self.vers_style(style) if self.clair else self.style(style)
        s, _ = self.entrees(x, cour, suiv, depuis, style)
        lpi, mx, my, lsx, lsy, rho, lev, av = self.melange(s)
        dx, dy = (cible[..., :1] - mx) / lsx.exp(), (cible[..., 1:2] - my) / lsy.exp()
        z = dx ** 2 + dy ** 2 - 2 * rho * dx * dy
        log_n = -z / (2 * (1 - rho ** 2)) - lsx - lsy - 0.5 * torch.log(1 - rho ** 2) - np.log(2 * np.pi)
        geste = -torch.logsumexp(lpi + log_n, -1)
        bce = nn.functional.binary_cross_entropy_with_logits
        tout = geste + bce(lev, cible[..., 2], reduction="none") + bce(av, avance, reduction="none")
        return (tout * masque).sum() / masque.sum(), (geste * masque).sum() / masque.sum()


def mettre_en_lot(modele, phrases, qui_index):
    """Phrases -> tenseurs remplis jusqu'à la plus longue. L'entrée d'un pas est le mouvement d'avant."""
    n = max(len(p) for _, _, p, _ in phrases)
    B = len(phrases)
    x, cible = np.zeros((B, n, 3), np.float32), np.zeros((B, n, 3), np.float32)
    cour, suiv = np.zeros((B, n), np.int64), np.zeros((B, n), np.int64)
    depuis, avance, masque = np.zeros((B, n), np.float32), np.zeros((B, n), np.float32), np.zeros((B, n), np.float32)
    for b, (texte, _, p, k) in enumerate(phrases):
        codes = modele.codes(texte) + [0]
        L = len(p)
        p = p * ECHELLE
        cible[b, :L], x[b, 1:L], masque[b, :L] = p, p[:-1], 1
        cour[b, :L] = [codes[i] for i in k]
        suiv[b, :L] = [codes[i + 1] for i in k]
        change = np.r_[True, k[1:] != k[:-1]]
        debut = np.maximum.accumulate(np.where(change, np.arange(L), 0))
        depuis[b, :L] = np.minimum(np.arange(L) - debut, 60) / 20
        avance[b, :L - 1] = k[1:] != k[:-1]
        avance[b, L - 1] = 1   # après le dernier point : le texte est fini
    if callable(qui_index):   # style en clair : les mesures de la personne, d'après d'autres de ses phrases
        style = np.array([qui_index(t, q) for t, q, _, _ in phrases], np.float32)
    else:
        style = np.array([qui_index[q] for _, q, _, _ in phrases])
    return tuple(torch.from_numpy(a) for a in (x, cible, cour, suiv, depuis, avance, style, masque))


def lots(phrases, r):
    """Lots de phrases de longueurs proches (moins de remplissage), dans un ordre au hasard."""
    ordre = sorted(r.permutation(len(phrases)), key=lambda i: len(phrases[i][2]) + r.random() * 40)
    paquets = [ordre[i:i + LOT] for i in range(0, len(ordre), LOT)]
    return [paquets[i] for i in r.permutation(len(paquets))]


# --- écrire ----------------------------------------------------------------------------------------------
@torch.no_grad()
def ecrire(modele, texte, style, soin=1.0, graine=0, par_lettre=80):
    """Une phrase, point par point -> liste de traits (x vers la droite, y vers le haut, en hauteurs de x)."""
    g = torch.Generator().manual_seed(graine)
    places = [i for i, c in enumerate(texte) if not c.isspace()]
    codes = modele.codes(texte) + [0]
    style = style.view(1, -1)
    x, etat, k, depuis, pos, traits, trait = torch.zeros(1, 1, 3), None, 0, 0, np.zeros(2), [], []
    while k < len(places) and len(trait) + sum(map(len, traits)) < par_lettre * len(places):
        i = places[k]
        s, etat = modele.entrees(x, torch.tensor([[codes[i]]]), torch.tensor([[codes[i + 1]]]),
                                 torch.tensor([[min(depuis, 60) / 20]]), style, etat)
        lpi, mx, my, lsx, lsy, rho, lev, av = (v[0, 0] for v in modele.melange(s, soin))
        m = torch.multinomial(lpi.exp(), 1, generator=g).item()
        a, b = torch.randn(2, generator=g)
        r = rho[m]
        dx = mx[m] + lsx[m].exp() * a
        dy = my[m] + lsy[m].exp() * (r * a + torch.sqrt(1 - r ** 2) * b)
        leve = float(torch.sigmoid(lev) > torch.rand(1, generator=g))
        pos = pos + np.array([float(dx), float(dy)]) / ECHELLE[:2]
        trait.append(pos.copy())
        if leve:
            traits.append(np.array(trait)), trait.clear()
        x = torch.tensor([[[float(dx), float(dy), leve]]])
        depuis += 1
        if torch.sigmoid(av) > torch.rand(1, generator=g) or depuis > par_lettre:
            k, depuis = k + 1, 0
    if trait:
        traits.append(np.array(trait))
    return [t for t in traits if len(t)]


def empreinte_moyenne(modele):
    """L'empreinte d'une personne « moyenne » : point de départ pour une personne nouvelle."""
    if modele.clair:
        with torch.no_grad():
            return modele.vers_style(torch.zeros(len(FORME)))
    return modele.style.weight.detach().mean(0)


def mesures_de(phrases):
    """Les 7 mesures de forme de chaque phrase [(texte, _, points, _)] : tableau (phrases, 7), NaN si incalculable."""
    from ecriture.geste import mesurer
    lignes = []
    for t, _, p, _ in phrases:
        m = mesurer(traits_de(p), t)
        lignes.append([np.nan if m[k] is None else m[k] for k in FORME])
    return np.array(lignes, float).reshape(-1, len(FORME))


def normer(norme, mesures):
    """Médiane des mesures de quelques phrases, ramenée autour de 0 (0 = personne moyenne pour ce qui manque)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = (np.nanmedian(mesures, 0) - norme[0]) / norme[1]
    return np.clip(np.nan_to_num(v), -4, 4).astype(np.float32)


@torch.no_grad()
def style_clair(modele, mesures):
    """Empreinte d'une personne nouvelle d'après les mesures de quelques-unes de ses phrases (tableau de mesures_de)."""
    return modele.vers_style(torch.from_numpy(normer(modele.norme.numpy(), mesures)))


def apprendre_style(modele, phrases, pas=150, vitesse=0.02):
    """L'empreinte d'une personne nouvelle, d'après quelques phrases [(texte, points, caractères)] : réseau figé,
    seuls les D_STYLE nombres de l'empreinte bougent. Part de la personne moyenne."""
    lot = mettre_en_lot(modele, [(t, 0, p, k) for t, p, k in phrases], {0: 0})
    for w in modele.parameters():
        w.requires_grad_(False)
    e = empreinte_moyenne(modele).clone().requires_grad_(True)
    opt = torch.optim.Adam([e], vitesse)
    for _ in range(pas):
        opt.zero_grad()
        modele.perte(lot, e)[0].backward()
        opt.step()
    for w in modele.parameters():
        w.requires_grad_(True)
    return e.detach()


@torch.no_grad()
def vraisemblance(modele, phrases, empreinte):
    """Perte du geste (plus bas = plus ressemblant) de ces phrases [(texte, points, caractères)] avec cette empreinte."""
    return modele.perte(mettre_en_lot(modele, [(t, 0, p, k) for t, p, k in phrases], {0: 0}), empreinte)[1].item()


def traits_de(points):
    """Points [dx, dy, lever] -> liste de traits (x vers la droite, y vers le haut)."""
    xy = np.cumsum(points[:, :2], 0)
    fins = np.flatnonzero(points[:, 2] > 0.5) + 1
    return [t for t in np.split(xy, fins) if len(t)]


def charger_modele(chemin=MODELE):
    sauve = torch.load(chemin, weights_only=False)
    modele = Phrases(sauve["alphabet"], sauve["personnes"], sauve.get("clair", False))
    modele.load_state_dict(sauve["poids"])
    return modele.eval(), sauve


# --- entraîner -------------------------------------------------------------------------------------------
def entrainer(epoques=EPOQUES, minutes=None, chemin=None, sur=None, pas_eval=None, clair=False):
    torch.manual_seed(0)
    chemin = chemin or (MODELE_CLAIR if clair else MODELE)
    preparer()
    toutes = charger(0)                                 # personnes de numéro pair seulement
    if clair:   # les mesures de chaque phrase, une fois pour toutes (quelques minutes)
        fichier = CACHE.parent / "mesures_pair.npy"
        if not fichier.exists():
            print("mesure des phrases d'entraînement…", flush=True)
            np.save(fichier, mesures_de(toutes))
        M = np.load(fichier)
    if sur:
        choix = np.random.default_rng(1).permutation(len(toutes))[:sur]
        toutes = [toutes[i] for i in choix]
        M = M[choix] if clair else None
    r = np.random.default_rng(0)
    melange = r.permutation(len(toutes))
    garde = set(melange[:max(LOT, len(toutes) // 20)])   # 5 % mis de côté pour suivre l'apprentissage
    appr, verif = [p for i, p in enumerate(toutes) if i not in garde], [p for i, p in enumerate(toutes) if i in garde]
    personnes = sorted({q for _, q, _, _ in toutes})
    qui_index = {q: i for i, q in enumerate(personnes)}
    if chemin.exists():
        modele, sauve = charger_modele(chemin)
        modele.train()
        epoque, suivi = sauve["epoque"], sauve["suivi"]
    else:
        alphabet = sorted({c for t, _, _, _ in toutes for c in t if not c.isspace()})
        modele, epoque, suivi = Phrases(alphabet, personnes, clair), 0, []
        if clair:
            modele.norme.copy_(torch.tensor(np.stack([np.nanmean(M, 0), np.nanstd(M, 0) + 1e-6])))
    if clair:   # chaque phrase reçoit les mesures de LUES autres phrases de la même personne, tirées à chaque fois
        rr, de, norme = np.random.default_rng(5), {}, modele.norme.numpy()
        for i, (_, q, _, _) in enumerate(toutes):
            de.setdefault(q, []).append(i)

        def qui_index(texte, q):
            autres = [i for i in de[q] if toutes[i][0] != texte]
            if not autres:   # aucune autre phrase de cette personne : la personne moyenne
                return np.zeros(len(FORME), np.float32)
            return normer(norme, M[rr.choice(autres, min(LUES, len(autres)), replace=False)])
    opt = torch.optim.Adam(modele.parameters(), 1e-3)
    if chemin.exists() and "opt" in sauve:
        opt.load_state_dict(sauve["opt"])
    lots_verif = [mettre_en_lot(modele, [verif[i] for i in l], qui_index) for l in lots(verif, np.random.default_rng(9))]

    def sauver():
        torch.save({"alphabet": modele.alphabet, "personnes": modele.personnes, "clair": clair, "poids": modele.state_dict(),
                    "opt": opt.state_dict(), "epoque": epoque, "suivi": suivi}, str(chemin) + ".tmp")
        Path(str(chemin) + ".tmp").replace(chemin)
        Path(str(chemin).replace(".pt", "_suivi.json")).write_text(json.dumps(suivi), "utf-8")

    def verifier():
        modele.eval()
        with torch.no_grad():
            v = float(np.mean([modele.perte(l)[1].item() for l in lots_verif]))
        modele.train()
        return v

    if sys.platform == "win32":   # le PC ne se met pas en veille tant que l'entraînement tourne (revient tout seul après)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    debut = time.time()
    print(f"{len(appr)} phrases d'apprentissage, {len(verif)} de vérification, {len(personnes)} personnes ; "
          f"{len(appr) // LOT} lots par époque", flush=True)
    try:
        while epoque < epoques:
            pertes, t0 = [], time.time()
            for n, l in enumerate(lots(appr, np.random.default_rng(100 + epoque))):
                opt.zero_grad()
                tout, geste = modele.perte(mettre_en_lot(modele, [appr[i] for i in l], qui_index))
                tout.backward()
                nn.utils.clip_grad_norm_(modele.parameters(), 3.0)
                opt.step()
                pertes.append(geste.item())
                if pas_eval and (n + 1) % pas_eval == 0:
                    print(f"  lot {n + 1} : perte {np.mean(pertes[-pas_eval:]):.3f} ; vérification {verifier():.3f} "
                          f"({time.time() - t0:.0f} s)", flush=True)
                if minutes and time.time() - debut > 60 * minutes:
                    raise KeyboardInterrupt
            epoque += 1
            suivi.append({"epoque": epoque, "apprentissage": float(np.mean(pertes)), "verification": verifier(),
                          "minutes": round((time.time() - t0) / 60, 1)})
            print(f"époque {epoque} : apprentissage {suivi[-1]['apprentissage']:.3f}, vérification "
                  f"{suivi[-1]['verification']:.3f} ({suivi[-1]['minutes']} min)", flush=True)
            sauver()
    except KeyboardInterrupt:
        print("arrêt : le réseau est sauvé, il reprendra à l'époque", epoque + 1, flush=True)
        sauver()
    return modele


if __name__ == "__main__":
    commande = sys.argv[1] if len(sys.argv) > 1 else "entrainer"
    if commande == "essai":
        chemin = DOSSIER / "modeles" / "essais" / "phrases_essai.pt"
        chemin.parent.mkdir(exist_ok=True)
        chemin.unlink(missing_ok=True)
        entrainer(epoques=1, minutes=5, chemin=chemin, sur=1500, pas_eval=10)
    elif commande == "entrainer":
        coeurs = [a for a in sys.argv[2:] if a.isdigit()]
        if coeurs:
            torch.set_num_threads(int(coeurs[0]))
        entrainer(clair="clair" in sys.argv[2:])
    elif commande == "ecrire":
        modele, _ = charger_modele()
        for t in ecrire(modele, sys.argv[2], modele.style.weight[0]):
            print(len(t), "points")

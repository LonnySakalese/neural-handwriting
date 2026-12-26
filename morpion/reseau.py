"""Le réseau joueur, en NumPy, dérivées écrites à la main.

Entrée : 3 plans de 15 × 15 (mes pions, ses pions, un plan de 1 pour que le réseau sente les bords).
Tronc : des convolutions 3 × 3 (chaque case regarde ses 8 voisines), suivies d'un ReLU.
Deux têtes :
- la politique : une convolution 1 × 1 donne une note par case → probabilité de jouer chaque case libre ;
- la valeur : moyenne du tronc sur la grille → un nombre entre -1 (je perds) et +1 (je gagne).
"""
import numpy as np

from morpion.regles import N

TAILLE = N * N


def en_plans(grilles):
    """(B, 225) grilles vues par le joueur au trait → (B, 3, 15, 15)."""
    g = grilles.reshape(-1, N, N)
    return np.stack([g == 1, g == 2, np.ones_like(g, bool)], 1).astype(np.float32)


def _colonnes(x):
    """(B, C, H, W) → (B*H*W, C*9) : pour chaque case, ses 3 × 3 voisines (zéros hors grille)."""
    B, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    v = np.stack([xp[:, :, dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)], 2)  # (B,C,9,H,W)
    return v.transpose(0, 3, 4, 1, 2).reshape(B * H * W, C * 9)


def _decolonnes(d, forme):
    B, C, H, W = forme
    v = d.reshape(B, H, W, C, 9).transpose(0, 3, 4, 1, 2)
    xp = np.zeros((B, C, H + 2, W + 2), d.dtype)
    for k in range(9):
        dy, dx = divmod(k, 3)
        xp[:, :, dy:dy + H, dx:dx + W] += v[:, :, k]
    return xp[:, :, 1:-1, 1:-1]


class Joueur:
    def __init__(self, filtres=32, couches=4, graine=0):
        rng = np.random.default_rng(graine)
        p, entree = {}, 3
        for k in range(couches):
            p[f"w{k}"] = (rng.standard_normal((entree * 9, filtres)) * np.sqrt(2 / (entree * 9))).astype(np.float32)
            p[f"b{k}"] = np.zeros(filtres, np.float32)
            entree = filtres
        p["wp"] = (rng.standard_normal((filtres, 1)) * np.sqrt(1 / filtres)).astype(np.float32)
        p["bp"] = np.zeros(1, np.float32)
        p["wv"] = (rng.standard_normal((filtres, 1)) * np.sqrt(1 / filtres)).astype(np.float32)
        p["bv"] = np.zeros(1, np.float32)
        self.p, self.couches = p, couches

    # ---------- en avant ----------
    def avant(self, x):
        """x (B,3,15,15) → notes des cases (B,225), valeur (B,), et ce qu'il faut garder pour la dérivée."""
        cache, h = [], x
        for k in range(self.couches):
            B, C, H, W = h.shape
            col = _colonnes(h)
            z = col @ self.p[f"w{k}"] + self.p[f"b{k}"]
            cache.append((col, h.shape, z))
            h = np.maximum(z, 0).reshape(B, H, W, -1).transpose(0, 3, 1, 2)
        B = h.shape[0]
        f = h.transpose(0, 2, 3, 1).reshape(B * TAILLE, -1)            # (B*225, F)
        notes = (f @ self.p["wp"] + self.p["bp"]).reshape(B, TAILLE)
        m = h.mean((2, 3))                                             # (B, F)
        valeur = np.tanh(m @ self.p["wv"] + self.p["bv"]).ravel()
        return notes, valeur, (cache, f, m, valeur)

    # ---------- en arrière ----------
    def arriere(self, d_notes, d_valeur, garde):
        cache, f, m, valeur = garde
        g, B = {}, d_notes.shape[0]
        dn = d_notes.reshape(B * TAILLE, 1)
        g["wp"], g["bp"] = f.T @ dn, dn.sum(0)
        df = dn @ self.p["wp"].T                                       # (B*225, F)
        dz_v = (d_valeur * (1 - valeur ** 2)).reshape(B, 1)
        g["wv"], g["bv"] = m.T @ dz_v, dz_v.sum(0)
        dm = dz_v @ self.p["wv"].T                                     # (B, F)
        dh = df.reshape(B, N, N, -1) + dm[:, None, None, :] / TAILLE   # (B,H,W,F)
        for k in reversed(range(self.couches)):
            col, forme, z = cache[k]
            dz = dh.reshape(-1, dh.shape[-1]) * (z > 0)
            g[f"w{k}"], g[f"b{k}"] = col.T @ dz, dz.sum(0)
            if k:
                dh = _decolonnes(dz @ self.p[f"w{k}"].T, forme).transpose(0, 2, 3, 1)
        return g

    # ---------- perte : imiter le coup, prédire le résultat ----------
    def perte(self, grilles, coups, resultats, poids_valeur=1.0):
        notes, valeur, garde = self.avant(en_plans(grilles))
        libre = grilles == 0
        notes = np.where(libre, notes, -1e9)
        notes = notes - notes.max(1, keepdims=True)
        prob = np.exp(notes)
        prob /= prob.sum(1, keepdims=True)
        B = len(coups)
        p_vu = prob[np.arange(B), coups]
        l_pol = -np.log(p_vu + 1e-12).mean()
        l_val = ((valeur - resultats) ** 2).mean()
        d_notes = prob.copy()
        d_notes[np.arange(B), coups] -= 1
        d_notes = np.where(libre, d_notes, 0) / B
        d_val = poids_valeur * 2 * (valeur - resultats) / B
        return l_pol, l_val, self.arriere(d_notes.astype(np.float32), d_val.astype(np.float32), garde), prob

    def choisir(self, grille_vue):
        """Le coup le plus probable pour le joueur au trait (grille vue de son côté)."""
        notes, valeur, _ = self.avant(en_plans(grille_vue[None]))
        notes = np.where(grille_vue == 0, notes[0], -np.inf)
        return int(notes.argmax()), float(valeur[0])

    def sauver(self, chemin):
        np.savez(chemin, **self.p)

    @classmethod
    def charger(cls, chemin):
        d = np.load(chemin)
        couches = sum(1 for k in d.files if k.startswith("w") and k[1:].isdigit())
        j = cls(d["w0"].shape[1], couches)
        j.p = {k: d[k] for k in d.files}
        return j


class Adam:
    def __init__(self, params, pas=1e-3, b1=0.9, b2=0.999):
        self.pas, self.b1, self.b2, self.t = pas, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def etape(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh, vh = self.m[k] / (1 - self.b1 ** self.t), self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= (self.pas * mh / (np.sqrt(vh) + 1e-8)).astype(params[k].dtype)


SYMETRIES = [(r, f) for r in range(4) for f in (False, True)]


def symetrie(grilles, coups, s):
    """Applique une des 8 symétries du carré aux grilles et aux coups (mêmes règles, exemples en plus)."""
    r, f = SYMETRIES[s]
    g = grilles.reshape(-1, N, N)
    idx = np.arange(TAILLE).reshape(N, N)
    g, idx = np.rot90(g, r, (1, 2)), np.rot90(idx, r)
    if f:
        g, idx = g[:, :, ::-1], idx[:, ::-1]
    inverse = np.empty(TAILLE, np.int64)
    inverse[idx.ravel()] = np.arange(TAILLE)
    return np.ascontiguousarray(g).reshape(-1, TAILLE), inverse[coups]

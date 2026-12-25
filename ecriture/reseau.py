"""Le réseau qui tient le stylo, en NumPy pur, rétropropagation écrite à la main.

caractère + personne (embeddings) + dernier mouvement + position du stylo
    -> mémoire LSTM -> mélange de 10 gaussiennes : où aller ensuite
                    -> 3 sorties : continuer le trait, lever le stylo, ou c'est fini
"""
import json

import numpy as np

from ecriture.plan import juger, viser
from ecriture.traits import FIN, LEVE, MAX_POINTS, PAS, TRACE

NB_G = 10                     # gaussiennes
D_CAR, D_STYLE, D_H = 32, 24, 160
D_GESTE = 10                  # mouvement (2), état du stylo (3), position (2), progression (3)
SIGMA_MIN = 0.08              # évite que le réseau devienne infiniment sûr de lui
RHO_MAX = 0.95
NB_PERSONNES = 60


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))  # borné : au-delà, l'exponentielle déborde


class Stylo:
    def __init__(self, alphabet, graine=0, precision=np.float32):
        self.alphabet, self.plans = alphabet, {}
        r = np.random.default_rng(graine)
        d_in = D_GESTE + D_CAR + D_STYLE
        sorties = 6 * NB_G + 3
        self.p = {
            "C": r.normal(0, 0.3, (len(alphabet), D_CAR)),
            "S": r.normal(0, 0.1, (NB_PERSONNES, D_STYLE)),
            "W": np.hstack([np.hstack([r.normal(0, 1 / np.sqrt(d_in), (d_in, D_H)) for _ in range(4)]).T,
                            np.hstack([np.linalg.qr(r.normal(size=(D_H, D_H)))[0] for _ in range(4)]).T]).T,
            "b": np.r_[np.zeros(D_H), np.ones(D_H), np.zeros(2 * D_H)],  # la mémoire garde tout au départ
            "V": r.normal(0, 0.05, (D_H, sorties)), "bv": np.r_[r.normal(0, 1, 3 * NB_G), np.zeros(3 * NB_G + 3)],
        }
        self.p = {k: v.astype(precision) for k, v in self.p.items()}

    # --- un pas de temps ---------------------------------------------------------------------------
    def _pas(self, x, h, c):
        """Portes du LSTM : entrée i, oubli f, sortie o, et contenu proposé g."""
        z = np.concatenate([x, h], 1)
        a = z @ self.p["W"] + self.p["b"]
        i, f, o = (sigmoide(a[:, k * D_H:(k + 1) * D_H]) for k in range(3))
        g = np.tanh(a[:, 3 * D_H:])
        c2 = f * c + i * g
        t = np.tanh(c2)
        return o * t, c2, (z, i, f, o, g, c, t)

    @staticmethod
    def _decouper(s):
        """Sorties brutes -> paramètres du mélange (parts, centres, largeurs, inclinaison) et du stylo."""
        parts, mx, my, lx, ly, r = (s[..., k * NB_G:(k + 1) * NB_G] for k in range(6))
        return parts, mx, my, np.exp(np.clip(lx, -7, 4)), np.exp(np.clip(ly, -7, 4)), np.tanh(r), s[..., 6 * NB_G:]

    # --- entraînement ------------------------------------------------------------------------------
    def perte(self, lot, gradients=True, bruit=None):
        """lot : x (T,N,10), y (T,N,2), etat (T,N), masque (T,N), car (N,), style (N,).

        Facultatif : poids_geste et poids_etat (T,N) remplacent le masque dans les gradients, pour insister
        sur certains instants. Les pertes renvoyées restent non pondérées, comparables d'un essai à l'autre.
        Renvoie (perte du geste, perte de l'état du stylo, gradients).
        """
        p, (T, N) = self.p, lot["etat"].shape
        type_ = p["W"].dtype
        fixe = np.hstack([p["C"][lot["car"]], p["S"][lot["style"]]])
        h = c = np.zeros((N, D_H), type_)
        memoire, H = [], np.empty((T, N, D_H), type_)
        for t in range(T):
            h, c, m = self._pas(np.hstack([lot["x"][t], fixe]), h, c)
            memoire.append(m)
            H[t] = h
        oubli = 1 if bruit is None else ((bruit.random(H.shape) > 0.15) / 0.85).astype(type_)
        Hd = H * oubli
        S = Hd @ p["V"] + p["bv"]
        parts, mx, my, ex, ey, tr, etat = self._decouper(S)
        sx, sy, rho = ex + SIGMA_MIN, ey + SIGMA_MIN, RHO_MAX * tr
        zx, zy = (lot["y"][..., :1] - mx) / sx, (lot["y"][..., 1:] - my) / sy
        r2 = 1 - rho ** 2
        q = zx ** 2 + zy ** 2 - 2 * rho * zx * zy
        pi = softmax(parts)
        logn = np.log(pi + 1e-20) - np.log(2 * np.pi * sx * sy) - 0.5 * np.log(r2) - q / (2 * r2)
        haut = logn.max(-1, keepdims=True)
        logp = haut[..., 0] + np.log(np.exp(logn - haut).sum(-1))
        pe = softmax(etat)
        juste = np.take_along_axis(pe, lot["etat"][..., None], -1)[..., 0]
        M, n = lot["masque"], lot["masque"].sum()
        pertes = float(-(logp * M).sum() / n), float(-(np.log(juste + 1e-12) * M).sum() / n)
        if not gradients:
            return *pertes, None

        # Rétropropagation : d'abord les sorties, puis le temps à l'envers.
        poids_g, poids_e = (lot.get(k, M) for k in ("poids_geste", "poids_etat"))
        gamma = softmax(logn)  # part de responsabilité de chaque gaussienne
        ax, ay = (zx - rho * zy) / r2, (zy - rho * zx) / r2
        dr = rho / r2 + zx * zy / r2 - q * rho / r2 ** 2
        de = pe.copy()
        np.put_along_axis(de, lot["etat"][..., None], (juste - 1)[..., None], -1)
        dS = np.concatenate([pi - gamma, -gamma * ax / sx, -gamma * ay / sy,
                             -gamma * (zx * ax - 1) / sx * ex, -gamma * (zy * ay - 1) / sy * ey,
                             -gamma * dr * RHO_MAX * (1 - tr ** 2), de], -1)
        dS[..., :6 * NB_G] *= (poids_g / n)[..., None]
        dS[..., 6 * NB_G:] *= (poids_e / n)[..., None]
        dS = dS.astype(type_)
        plat = dS.reshape(-1, dS.shape[-1])
        g = {"V": Hd.reshape(-1, D_H).T @ plat, "bv": plat.sum(0)}
        dH = (dS @ p["V"].T) * oubli
        dh = dc = np.zeros((N, D_H), type_)
        dfixe = np.zeros_like(fixe)
        Z, DA = np.empty((T, N, len(p["W"])), type_), np.empty((T, N, 4 * D_H), type_)
        for t in reversed(range(T)):
            z, i, f, o, gg, c0, th = memoire[t]
            dh = dh + dH[t]
            dc = dc + dh * o * (1 - th ** 2)
            da = np.hstack([dc * gg * i * (1 - i), dc * c0 * f * (1 - f), dh * th * o * (1 - o), dc * i * (1 - gg ** 2)])
            Z[t], DA[t] = z, da
            dz = da @ p["W"].T
            dfixe += dz[:, D_GESTE:-D_H]
            dh, dc = dz[:, -D_H:], dc * f
        DA = DA.reshape(-1, 4 * D_H)
        g["W"], g["b"] = Z.reshape(len(DA), -1).T @ DA, DA.sum(0)  # tous les instants d'un seul coup
        g["C"], g["S"] = np.zeros_like(p["C"]), np.zeros_like(p["S"])
        np.add.at(g["C"], lot["car"], dfixe[:, :D_CAR])
        np.add.at(g["S"], lot["style"], dfixe[:, D_CAR:])
        return *pertes, g

    # --- écriture ----------------------------------------------------------------------------------
    def tracer(self, texte, style=None, soin=0.8, graine=None, controle=False, suivre=None):
        """Trace chaque caractère de `texte` (tous dans l'alphabet). Renvoie [(positions, états), ...].

        style : numéro de personne, ou vecteur de style. soin : 0 = au hasard du réseau, 1 = très appliqué.
        controle : suit le plan de chaque lettre ; un tracé qui déborde ou s'arrête trop tôt reprend à la
        dernière étape correcte (`self.reprises` compte ces reprises).
        suivre : numéro d'un caractère ; `self.suivi` garde alors ce que le réseau a fait à chaque point.
        """
        r = np.random.default_rng(graine)
        p, N = self.p, len(texte)
        self.reprises, self.suivi = np.zeros(N, int), []
        if N == 0:
            return []
        if style is None:
            style = p["S"].mean(0)
        elif np.ndim(style) == 0:
            style = p["S"][style]
        fixe = np.hstack([p["C"][[self.alphabet.index(x) for x in texte]], np.tile(style, (N, 1))])
        reference = np.array([self.reference(x) for x in texte])
        suivis = np.array([controle and x in self.plans for x in texte])
        temperature = 1 - 0.95 * soin
        type_ = p["W"].dtype
        e = {"h": np.zeros((N, D_H), type_), "c": np.zeros((N, D_H), type_), "pos": np.zeros((N, 2)),
             "mouvement": np.zeros((N, 2)), "etat": np.full(N, LEVE), "n": np.zeros(N, int), **Progression(N).e}
        depart = {k: v.copy() for k, v in e.items()}
        etape = {k: v.copy() for k, v in e.items()}  # dernière étape correcte de chaque lettre
        P, Q = np.zeros((N, MAX_POINTS, 2)), np.full((N, MAX_POINTS), FIN)
        actifs = np.arange(N)
        while len(actifs):
            i, n = actifs, len(actifs)
            prog = Progression.de({k: e[k][i] for k in Progression.CLES})
            x = entree(e["mouvement"][i], e["etat"][i], e["pos"][i], prog.valeurs(reference[i])).astype(type_)
            h, c, portes = self._pas(np.hstack([x, fixe[i]]), e["h"][i], e["c"][i])
            parts, mx, my, ex, ey, tr, s = self._decouper(h @ p["V"] + p["bv"])
            pi, l = softmax(parts / max(temperature, 0.05)), np.arange(n)
            k = (pi.cumsum(1) > r.random((n, 1)) * 0.999999).argmax(1)
            a, b = r.normal(size=(2, n)) * np.sqrt(temperature)
            rho = RHO_MAX * tr[l, k]
            mouvement = np.stack([mx[l, k] + (ex[l, k] + SIGMA_MIN) * a,
                                  my[l, k] + (ey[l, k] + SIGMA_MIN) * (rho * a + np.sqrt(1 - rho ** 2) * b)], 1)
            etat = (softmax(s / max(temperature, 0.3)).cumsum(1) > r.random((n, 1)) * 0.999999).argmax(1)
            pos = e["pos"][i] + mouvement * PAS
            voulu = pos.copy()
            for j in np.flatnonzero(suivis[i] & (e["etat"][i] == LEVE) & (e["n"][i] > 0)):  # le stylo va se reposer
                z, m = i[j], e["n"][i[j]]
                pos[j] = viser(self.plans[texte[z]], P[z, :m], Q[z, :m], pos[j])
                mouvement[j] = (pos[j] - e["pos"][z]) / PAS  # le réseau doit savoir où il est vraiment
            vu = np.flatnonzero(i == suivre) if suivre is not None else ()
            for j in vu:
                self.suivi.append({
                    "n": int(e["n"][suivre]), "entree": x[j], "neurones": h[j],
                    "garde": portes[2][j].mean(), "ecrit": portes[1][j].mean(),
                    "parts": pi[j], "centres": e["pos"][suivre] + np.stack([mx[j], my[j]], 1) * PAS,
                    "largeurs": (np.stack([ex[j], ey[j]], 1) + SIGMA_MIN) * PAS * np.sqrt(temperature), "pente": RHO_MAX * tr[j],
                    "zone": int(k[j]), "stylo": softmax(s[j] / max(temperature, 0.3)), "etat": int(etat[j]),
                    "voulu": voulu[j], "pos": pos[j].copy(), "avis": None, "reprise": False, "etape": False})
            prog.avancer(pos, mouvement, e["etat"][i] != TRACE)
            P[i, e["n"][i]], Q[i, e["n"][i]] = pos, etat
            for nom, v in {"h": h, "c": c, "pos": pos, "mouvement": mouvement, "etat": etat, **prog.e}.items():
                e[nom][i] = v
            e["n"][i] += 1
            fini = (etat == FIN) | (e["n"][i] >= MAX_POINTS)
            avancement = e["long"][i] / reference[i]
            nouvelle = e["traits"][i] + e["extremes"][i] > etape["traits"][i] + etape["extremes"][i]
            for j in np.flatnonzero(suivis[i] & (fini | nouvelle | (avancement > 1))):
                z, m = i[j], e["n"][i[j]]
                avis = juger(self.plans, texte[z], P[z, :m], Q[z, :m], avancement[j], fini[j])
                reprend = avis != "bon" and self.reprises[z] < 12
                if z == suivre:
                    self.suivi[-1].update(avis=avis, reprise=bool(reprend), etape=bool(nouvelle[j]))
                if reprend:
                    self.reprises[z] += 1
                    # À la 3e reprise, on refait toute la lettre.
                    retour = depart if avis == "lettre" or self.reprises[z] % 3 == 0 else etape
                    for nom in e:
                        e[nom][z] = retour[nom][z]
                        etape[nom][z] = retour[nom][z]
                    fini[j] = False
                elif avis == "bon" and nouvelle[j]:
                    for nom in e:
                        etape[nom][z] = e[nom][z]
            actifs = i[~fini]
        for z in range(N):
            Q[z, e["n"][z] - 1] = FIN
        return [(P[z, :e["n"][z]], Q[z, :e["n"][z]]) for z in range(N)]

    def reference(self, lettre):
        """Longueur d'encre habituelle de cette lettre."""
        return self.plans[lettre]["longueur"] if lettre in self.plans else 4.0

    # --- fichiers ----------------------------------------------------------------------------------
    def sauver(self, chemin):
        np.savez_compressed(chemin, alphabet=json.dumps(self.alphabet), plans=json.dumps(self.plans),
                            **{k: v.astype(np.float16) for k, v in self.p.items()})

    @classmethod
    def charger(cls, chemin):
        r = object.__new__(cls)
        with np.load(chemin, allow_pickle=False) as d:
            r.alphabet = json.loads(str(d["alphabet"]))
            r.plans = json.loads(str(d["plans"])) if "plans" in d.files else {}
            r.p = {k: d[k].astype(np.float32) for k in d.files if k not in ("alphabet", "plans")}
        manque = D_GESTE + D_CAR + D_STYLE + D_H - len(r.p["W"])
        if manque:  # réseau d'avant les repères de progression : il les ignore au départ
            r.p["W"] = np.insert(r.p["W"], [D_GESTE - manque] * manque, 0, axis=0)
        return r


class Progression:
    """Où en est chaque tracé : longueur d'encre, traits commencés, sommets et creux passés."""
    CLES = ("long", "traits", "extremes", "sens", "haut", "bas")

    def __init__(self, n):
        self.e = {k: np.zeros(n) for k in self.CLES}

    @classmethod
    def de(cls, e):
        p = object.__new__(cls)
        p.e = e
        return p

    def avancer(self, pos, mouvement, nouveau, seuil=0.25):
        """`nouveau` : le stylo arrive en l'air, un trait commence."""
        e, y = self.e, pos[:, 1]
        e["traits"] = e["traits"] + nouveau
        e["long"] = e["long"] + np.where(nouveau, 0, np.hypot(*mouvement.T) * PAS)
        haut = np.where(nouveau, y, np.maximum(e["haut"], y))
        bas = np.where(nouveau, y, np.minimum(e["bas"], y))
        sens = np.where(nouveau, 0, e["sens"])
        sommet = (sens >= 0) & (y < haut - seuil)
        creux = ~sommet & (sens <= 0) & (y > bas + seuil)
        e["extremes"] = e["extremes"] + sommet + creux
        e["sens"] = np.where(sommet, -1, np.where(creux, 1, sens))
        e["haut"], e["bas"] = np.where(creux, y, haut), np.where(sommet, y, bas)

    def valeurs(self, reference):
        return np.stack([self.e["long"] / reference, self.e["traits"] / 2, self.e["extremes"] / 4], 1)


def entree(mouvement, etat, pos, progression):
    """Ce que le réseau perçoit : son dernier mouvement, l'état du stylo, sa position et son avancement."""
    return np.concatenate([mouvement, np.eye(3)[etat], pos, progression], -1)


def virages(y, etat, masque):
    """(T,N) : 1 aux instants où le trait change de sens de courbure (le milieu d'un S, le retour vers le centre
    après le demi-arc d'un 8), à l'intérieur d'un trait ; et aux instants voisins."""
    vu = np.zeros_like(masque)
    tourne = y[:-1, :, 0] * y[1:, :, 1] - y[:-1, :, 1] * y[1:, :, 0]          # sens du virage entre deux pas
    dans_trait = (etat[:-1] == TRACE) & (masque[1:] > 0)
    tourne = np.where(dans_trait, tourne, 0)
    lisse = np.copy(tourne)
    lisse[1:-1] = (tourne[:-2] + tourne[1:-1] + tourne[2:]) / 3
    seuil = 0.3 * np.median(np.abs(tourne[dans_trait])) if dans_trait.any() else 0  # ignore les petites hésitations
    signe = np.where(np.abs(lisse) > seuil, np.sign(lisse), 0)
    for n in range(y.shape[1]):
        dernier = 0
        for t in range(len(signe)):
            if not dans_trait[t, n]:
                dernier = 0
                continue
            if signe[t, n] and dernier and signe[t, n] != dernier:
                vu[t:t + 2, n] = 1    # le pas où il change de sens, et le suivant
            if signe[t, n]:
                dernier = signe[t, n]
    return vu * masque


def assembler(stylo, exemples, precision=np.float32, moments=1, avec_virages=False):
    """Met plusieurs exemples côte à côte, complétés par du vide masqué.

    `moments` > 1 : les instants où le tracé s'organise comptent `moments` fois plus dans l'apprentissage :
    décider de lever le stylo ou de s'arrêter (état du stylo), et choisir où le reposer (le saut en l'air).
    `avec_virages` : aussi les instants où la courbe change de sens (voir virages).
    """
    T, N = max(len(e[3]) for e in exemples), len(exemples)
    x, y = np.zeros((T, N, D_GESTE), precision), np.zeros((T, N, 2), precision)
    etat, masque = np.zeros((T, N), int), np.zeros((T, N), precision)
    for n, (_, _, _, pos, et) in enumerate(exemples):
        t = len(pos)
        avant = np.vstack([[0, 0], pos])
        y[:t, n] = np.diff(avant, axis=0) / PAS
        x[:t, n, :-3] = entree(np.vstack([[0, 0], y[:t - 1, n]]), np.r_[LEVE, et[:-1]], avant[:-1], np.zeros((t, 0)))
        etat[:t, n], masque[:t, n] = et, 1
    reference = np.array([stylo.reference(e[0]) for e in exemples])
    prog, pos = Progression(N), np.zeros((N, 2))
    for t in range(1, T):  # les repères au temps t décrivent les points déjà tracés
        pos = pos + y[t - 1] * PAS
        prog.avancer(pos, y[t - 1], x[t - 1, :, 2] == 0)
        x[t, :, -3:] = prog.valeurs(reference)
    lot = {"x": x, "y": y, "etat": etat, "masque": masque}
    if moments != 1:
        saut = np.zeros_like(masque)
        saut[1:] = etat[:-1] == LEVE
        lot["poids_etat"] = masque * (1 + (moments - 1) * (etat != TRACE))
        cles = np.maximum(saut, virages(y, etat, masque)) if avec_virages else saut
        lot["poids_geste"] = masque * (1 + (moments - 1) * cles)
    return lot | {
            "car": np.array([stylo.alphabet.index(e[0]) for e in exemples]), "style": np.array([e[1] for e in exemples])}

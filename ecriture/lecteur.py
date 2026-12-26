"""Les deux juges de l'écriture. Une lettre n'est ratée que si les deux la refusent.

Le lecteur est un second réseau, qui reconnaît la forme des lettres. Le juge du geste compare le mouvement
du stylo aux vrais exemples.

Le lecteur connaît les lettres déjà étudiées, plus une réponse « ¤ » pour tout ce qui n'y ressemble pas.
"""
import numpy as np

from ecriture.reseau import softmax
from ecriture.traits import TRACE

H, L, FLOU, CACHE = 9, 8, 0.55, 256
AUTRE = "¤"  # « ce n'est aucune de ces lettres »
PAS_DES_LETTRES = "3478?@$€%<>"  # pour que le lecteur sache encore dire « ¤ » quand il connaît tout l'alphabet
JUMELLES = "cosuvwxz"          # minuscules de même forme que leur majuscule : trop petites, donc refusées
# Même trait, seule la place change : l'apostrophe est au-dessus d'un espace, l'accent aigu au-dessus d'une lettre.
# Seul, sans voisin, un tracé ne peut pas être l'un plutôt que l'autre.
MEME_TRAIT = {"'": "´", "´": "'"}


def reconnu(voulu, lu):
    """Le juge a-t-il lu le caractère voulu, ou un caractère au trait identique ?"""
    return lu == voulu or MEME_TRAIT.get(voulu) == lu


def forme(pos, etats):
    """Où passe l'encre et dans quelle orientation, sur une grille de 9 x 8 ; plus la taille et la hauteur."""
    a, b, trace = pos[:-1], pos[1:], etats[:-1] == TRACE
    d, milieux = (b - a)[trace], ((a + b) / 2)[trace]
    isoles = np.r_[True, ~trace] & (etats != TRACE)  # points posés sans tracer, comme celui du i
    p = np.vstack([milieux, pos[isoles]])
    encre = np.r_[np.hypot(*d.T), np.full(isoles.sum(), .15)]
    angle = 2 * np.arctan2(d[:, 1], d[:, 0])
    canaux = np.zeros((5, len(p)))
    canaux[0] = 1
    for i in range(4):  # horizontal, diagonale, vertical, autre diagonale
        canaux[i + 1, :len(d)] = np.maximum(0, np.cos(angle - i * np.pi / 2))
    bas, haut = pos.min(0), pos.max(0)
    l, h = haut - bas
    ex, ey = max(l, .45 * h, .35), max(h, .8 * l, .35)
    u = (p - (bas + haut) / 2) / [ex, ey] + .5
    gx = np.exp(-(np.arange(L)[:, None] + .5 - u[:, 0] * L) ** 2 * .35 / FLOU ** 2)
    gy = np.exp(-(np.arange(H)[:, None] + .5 - u[:, 1] * H) ** 2 * .35 / FLOU ** 2)
    grille = np.einsum("on,yn,xn->oyx", canaux * encre / ey, gy, gx)
    return np.r_[np.sqrt(grille.ravel()), l / 2, h / 2, bas[1], haut[1] / 2]


def formes(dessins):
    return np.array([forme(*d) for d in dessins], np.float32)


def varier(pos, r):
    """Change la taille, la pente et la hauteur, comme le ferait une autre personne."""
    a, b = r.normal(1, .12, 2)
    return pos @ np.array([[a, 0], [r.normal(0, .15), b]]) + [0, r.normal(0, .08)]


def reconnaitre(p, X):
    return (np.maximum(0, X @ p[0] + p[1]) @ p[2] + p[3]).argmax(1)


def entrainer(X, Y, n, tours=12, graine=0):
    r = np.random.default_rng(graine)
    p = [r.normal(0, .05, (X.shape[1], CACHE)), np.zeros(CACHE), r.normal(0, .05, (CACHE, n)), np.zeros(n)]
    p = [w.astype(np.float32) for w in p]
    m, v, t = [0 * w for w in p], [0 * w for w in p], 0
    for tour in range(tours):
        for l in np.array_split(r.permutation(len(X)), max(1, len(X) // 100)):
            x = X[l]
            garde = (r.random((len(l), CACHE), np.float32) > .4) / np.float32(.6)
            cache = np.maximum(0, x @ p[0] + p[1]) * garde
            d = softmax(cache @ p[2] + p[3])
            d[np.arange(len(l)), Y[l]] -= 1
            d /= len(l)
            dc = (d @ p[2].T) * (cache > 0) * garde
            t += 1
            for k, g in enumerate((x.T @ dc, dc.sum(0), cache.T @ d, d.sum(0))):
                m[k] = .9 * m[k] + .1 * g
                v[k] = .999 * v[k] + .001 * g * g
                p[k] -= .002 * (1 - tour / tours) / (1 - .9 ** t) * m[k] / (np.sqrt(v[k] / (1 - .999 ** t)) + 1e-8)
    return p


class Lecteur:
    """`reussite[lettre]` : part des vraies lettres reconnues chez des personnes jamais vues par le lecteur."""

    def __init__(self, exemples, lettres, graine=0):
        r = np.random.default_rng(graine)
        self.reponses = lettres + AUTRE
        if lettres.isalpha():
            famille = str.isupper if lettres.isupper() else str.islower
            autres = PAS_DES_LETTRES[:9] + (JUMELLES if lettres.isupper() else "")
            ex = [e for e in exemples if (famille(e[0]) and e[0].isascii()) or e[0] in autres]
        else:
            ex = [e for e in exemples if e[0] in lettres + PAS_DES_LETTRES]
        Y = np.array([self.reponses.index(e[0]) if e[0] in lettres else len(lettres) for e in ex])
        qui = np.array([e[1] for e in ex])
        X = [formes([(e[3], e[4]) for e in ex])] + [formes([(varier(e[3], r), e[4]) for e in ex]) for _ in range(3)]
        lu = np.zeros(len(ex), int)
        for pli in range(3):
            test = qui % 3 == pli
            p = entrainer(np.vstack([x[~test] for x in X]), np.tile(Y[~test], 4), len(self.reponses))
            lu[test] = reconnaitre(p, X[0][test])
        self.reussite = {c: float((lu[Y == i] == i).mean()) for i, c in enumerate(self.reponses)}
        # ce qu'il a lu chez chaque vraie personne, sans l'avoir vue : (caractère, personne, essai) -> réponse
        self.croise = {(e[0], e[1], e[2]): self.reponses[i] for e, i in zip(ex, lu)}
        self.p = entrainer(np.vstack(X), np.tile(Y, 4), len(self.reponses))

    def lire(self, dessins):
        """Une réponse par dessin."""
        return "".join(self.reponses[i] for i in reconnaitre(self.p, formes(dessins)))


class JugeGeste:
    """Cherche les 5 vrais gestes les plus proches. Répond « ¤ » si aucun ne ressemble vraiment."""

    def __init__(self, par_lettre):
        """`par_lettre[AUTRE]`, s'il existe, contient des gestes à refuser."""
        exemples = [e for v in par_lettre.values() for e in v]
        self.gestes = np.array([self._geste(e[3]) for e in exemples])
        self.lettres = np.array([c for c, v in par_lettre.items() for _ in v])
        qui = self.qui = np.array([e[1] for e in exemples])
        d = ((self.gestes[:, None] - self.gestes[None]) ** 2).sum(-1) if len(exemples) < 500 else np.array(
            [((self.gestes - g) ** 2).sum(1) for g in self.gestes])
        d[qui[:, None] == qui] = np.inf  # jugé sans les exemples de la même personne
        self.limite = np.quantile(d.min(1), 0.98)
        lu = [self._vote(x) for x in d]
        self.reussite = {c: float(np.mean([a == c for a, b in zip(lu, self.lettres) if b == c])) for c in par_lettre}

    @staticmethod
    def _geste(pos, n=24):
        """24 points à distance égale le long du geste, centrés en largeur."""
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(pos, axis=0).T))]
        s = np.linspace(0, d[-1], n)
        g = np.stack([np.interp(s, d, pos[:, k]) for k in (0, 1)], 1)
        return (g - [g[:, 0].mean(), 0]).ravel()

    def _vote(self, d):
        proches = np.argsort(d)[:5]
        if d[proches[0]] > self.limite:
            return AUTRE
        lettres, nombre = np.unique(self.lettres[proches], return_counts=True)
        return str(lettres[nombre.argmax()])

    def lire_sans(self, pos, personne):
        """Lit un vrai geste sans regarder les exemples de la même personne."""
        d = ((self.gestes - self._geste(pos)) ** 2).sum(1)
        d[self.qui == personne] = np.inf
        return self._vote(d)

    def lire(self, dessins):
        return "".join(self._vote(((self.gestes - self._geste(p)) ** 2).sum(1)) for p, _ in dessins)

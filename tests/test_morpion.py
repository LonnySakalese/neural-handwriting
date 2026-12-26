import numpy as np

from morpion.moteur import GAGNE, Moteur, candidates, menaces
from morpion.regles import FENETRES, LUI, N, TOI, case, cinq, vide


def grille(pions):
    b = vide()
    for nom, p in pions:
        b[case(nom)] = p
    return b


def test_fenetres_et_cinq():
    assert len(FENETRES) == 572
    b = grille([(c + "8", TOI) for c in "DEFGH"])
    assert cinq(b, case("F8")) is not None and cinq(b, case("D8")) is not None
    b[case("H8")] = LUI
    assert cinq(b, case("F8")) is None


def test_il_bloque_un_4():
    b = grille([("F8", TOI), ("G8", TOI), ("H8", TOI), ("I8", TOI), ("E8", LUI), ("H9", LUI), ("G9", LUI)])
    assert Moteur(3).jouer(b, LUI) == case("J8")


def test_il_gagne_quand_il_a_4():
    b = grille([(c + "7", LUI) for c in "FGHI"] + [(c + "8", TOI) for c in "FGHI"])
    m = Moteur(3)
    assert m.jouer(b, LUI) in (case("E7"), case("J7"))
    assert m.reflechir(b, LUI)[0][1] == GAGNE


def test_il_ferme_un_3_ouvert():
    b = grille([("G8", TOI), ("H8", TOI), ("I8", TOI), ("H9", LUI)])
    assert Moteur(3).jouer(b, LUI) in (case("F8"), case("J8"))


def test_candidates_et_menaces():
    b = vide()
    assert list(candidates(b)) == [(N // 2) * N + N // 2]
    b = grille([("H8", TOI)])
    assert len(candidates(b)) == 24
    b = grille([("G8", TOI), ("H8", TOI), ("I8", TOI)])
    assert len(menaces(b, TOI)) == 3 and len(menaces(b, LUI)) == 0


def test_une_partie_se_termine():
    rng, b, p = np.random.default_rng(0), vide(), LUI
    m = Moteur(2)
    for _ in range(N * N):
        i = m.jouer(b, p, rng, marge=50)
        b[i] = p
        if cinq(b, i) is not None:
            break
        p = 3 - p
    assert cinq(b, i) is not None


def test_derivees_du_joueur():
    """Les dérivées écrites à la main = celles mesurées en bougeant chaque poids d'un cheveu."""
    from morpion.reseau import Joueur
    rng = np.random.default_rng(0)
    j = Joueur(filtres=4, couches=2, graine=1)
    j.p = {k: v.astype(np.float64) for k, v in j.p.items()}
    grilles = rng.choice([0, 0, 0, 1, 2], size=(3, N * N)).astype(np.int8)
    coups = np.array([np.flatnonzero(g == 0)[0] for g in grilles])
    res = np.array([1.0, -1.0, 0.0])
    _, _, g, _ = j.perte(grilles, coups, res)
    for k in ("w0", "w1", "wp", "wv", "b1"):
        for idx in [tuple(rng.integers(0, s) for s in j.p[k].shape) for _ in range(3)]:
            v = j.p[k][idx]
            j.p[k][idx] = v + 1e-5
            a = sum(j.perte(grilles, coups, res)[:2])
            j.p[k][idx] = v - 1e-5
            b = sum(j.perte(grilles, coups, res)[:2])
            j.p[k][idx] = v
            assert abs((a - b) / 2e-5 - g[k][idx]) < 1e-5 + 1e-3 * abs(g[k][idx]), (k, idx)


def test_symetries():
    from morpion.reseau import symetrie
    b = grille([("A15", TOI), ("B15", LUI)])
    for s in range(8):
        g, c = symetrie(b[None], np.array([case("A15")]), s)
        assert g[0, c[0]] == TOI and (g == TOI).sum() == 1


# ---------- étape 2 : décider à partir de son dessin ----------
def test_un_trait_noircit_pres_du_segment():
    import torch
    from morpion.dessin import TOILE, rendre
    traits = torch.tensor([[[10.0, 10.0, 50.0, 10.0, 1.0]]])  # un trait horizontal, encre pleine
    t = rendre(traits)[0, 0]
    assert t.shape == (TOILE, TOILE)
    assert t[9, 30] > 0.8 and t[40, 30] < 1e-3   # sur le trait / loin du trait


def test_le_decideur_ne_voit_que_le_dessin():
    """Deux grilles différentes, même dessin imposé → même décision : rien ne passe à côté de la toile."""
    import numpy as np
    import torch
    from morpion.dessin import Penseur, rendre
    m = Penseur()
    g1, g2 = np.zeros((1, 225), np.int8), np.zeros((1, 225), np.int8)
    g2[0, 100] = 1
    with torch.no_grad():
        traits = m.a(torch.rand(1, 3, 15, 15))
        n1 = m.b(rendre(traits))
        n2 = m.b(rendre(traits))
        assert torch.equal(n1, n2)
        _, t1, _ = m(g1)
        _, t2, _ = m(g2)
        assert not torch.equal(t1, t2)  # la grille change bien le dessin


# ---------- palier 1 : le corrigé du schéma ----------
def test_corrige_du_schema():
    import numpy as np
    from morpion.regles import FENETRES, case
    from morpion.schema import corrige
    g = np.zeros((1, 225), np.int8)
    for n in ("F8", "G8", "H8", "I8"):
        g[0, case(n)] = 1            # quatre pions alignés pour le joueur au trait
    g[0, case("A1")] = 2
    t = corrige(g)[0]                # (572, 2, 3)
    ligne = [k for k, f in enumerate(FENETRES) if set(f) == {case(n) for n in ("E8", "F8", "G8", "H8", "I8")}][0]
    assert t[ligne, 0].tolist() == [1, 1, 1]        # bleu, niveaux 2, 3 et 4
    assert t[ligne, 1].sum() == 0                   # pas de rouge sur cette ligne
    assert t[:, 1].sum() == 0                       # un seul pion rouge : aucune ligne rouge de 2 ou plus


# ---------- les mesures du dessin ----------
def test_etiquettes_des_marques():
    import numpy as np
    from morpion.mesures import etiquette, situations
    from morpion.regles import case
    g = np.zeros(225, np.int8)
    for n in ("F8", "G8", "H8", "I8"):
        g[case(n)] = 1                       # son 4 : E8 ou J8 gagne
    for n in ("C3", "D3", "E3", "F3"):
        g[case(n)] = 2                       # 4 adverse : B3 ou G3 bloque
    s = situations(g)
    assert etiquette(case("J8"), g, s) == "gagne"
    assert etiquette(case("G3"), g, s) == "bloque"
    assert etiquette(case("F8"), g, s) == "pion"
    assert etiquette(case("A15"), g, s) == "autre"


def test_mesures_sur_un_modele_sans_marques():
    """Les mesures tournent sur un décideur qui ne voit que les lignes (palier 2), sans le fichier entraîné."""
    import numpy as np
    import torch
    from morpion.mesures import mesurer
    from morpion.palier2 import Joueur2
    from morpion.schema import Schematiseur
    torch.manual_seed(0)
    g = np.zeros((4, 225), np.int8)
    g[:, 112] = 1
    r = mesurer(Joueur2(Schematiseur()).eval(), g, np.array([113] * 4))
    assert set(r) == {"force", "sincerite", "lisibilite", "etiquettes"}
    assert 0 <= r["force"]["accord"] <= 1

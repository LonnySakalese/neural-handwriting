import numpy as np
import pytest

from ecriture import traits
from ecriture.ecrire import ecrire
from ecriture.reseau import Progression, Stylo, assembler
from ecriture.plan import formes, juger, planifier
from ecriture.groupes import GROUPES
from ecriture.lecteur import JugeGeste, forme
from ecriture.serveur import MOTS, lire_demande


def exemple(c, personne, points, etats):
    return c, personne, 1, np.array(points, float), np.array(etats)


@pytest.fixture
def stylo():
    return Stylo("ab", precision=np.float64)


def test_gradients(stylo):
    """La rétropropagation à la main doit égaler la pente mesurée en bougeant chaque poids."""
    lot = assembler(stylo, [exemple("a", 3, [[0, .2], [.1, .3], [.4, 1], [.5, .9]], [0, 1, 0, 2]),
                           exemple("b", 5, [[.1, 1], [0, .5]], [0, 2])], np.float64)
    *_, g = stylo.perte(lot)
    r = np.random.default_rng(1)
    for nom, w in stylo.p.items():
        candidats = np.argwhere(np.abs(g[nom]) > 1e-6)
        for i in map(tuple, candidats[r.choice(len(candidats), 12)]):
            depart, pertes = w[i], []
            for e in (1e-5, -1e-5):
                w[i] = depart + e
                pertes.append(sum(stylo.perte(lot, gradients=False)[:2]))
            w[i] = depart
            assert (pertes[0] - pertes[1]) / 2e-5 == pytest.approx(g[nom][i], rel=1e-3, abs=1e-8), nom


def test_le_vide_ne_compte_pas(stylo):
    court = exemple("b", 5, [[.1, 1], [0, .5]], [0, 2])
    long = exemple("a", 3, [[0, .1 * k] for k in range(9)], [0] * 8 + [2])
    seul = [sum(stylo.perte(assembler(stylo, [e], np.float64), False)[:2]) * len(e[3]) for e in (court, long)]
    assert sum(stylo.perte(assembler(stylo, [court, long], np.float64), False)[:2]) * 11 == pytest.approx(sum(seul))


def test_sequence_aller_retour():
    t = [np.array([[1., 0], [1, 1]]), np.array([[2., .5]])]
    pos, etats = traits.en_sequence(t)
    a, b = traits.en_traits(pos, etats)
    np.testing.assert_allclose(a[[0, -1]], [[0, 0], [0, 1]])
    np.testing.assert_allclose(b, [[1, .5]])


def test_tracer(stylo):
    assert stylo.tracer("") == []
    un, deux = (stylo.tracer("ab", style=2, graine=7) for _ in range(2))
    assert len(un) == 2
    for (p, e), (p2, _) in zip(un, deux):
        assert len(p) == len(e) and np.isfinite(p).all()
        np.testing.assert_array_equal(p, p2)


def test_mise_en_page(stylo):
    d = ecrire(stylo, "ab ba\n\nœ’€b", largeur=5, graine=1)
    assert d["ignores"] == ["'", "e", "o", "€"]
    assert d["lignes"] >= 3
    assert ecrire(stylo, " \n ")["traits"] == []
    assert ecrire(stylo, "ab", lettres="a")["ignores"] == ["b"]


def test_les_groupes_couvrent_l_alphabet():
    assert sorted("".join(GROUPES)) == list("abcdefghijklmnopqrstuvwxyz")
    for n, mots in MOTS.items():
        assert set("".join(mots)) <= set("".join(GROUPES[:n]))


def test_forme_distingue_les_directions():
    barre = lambda x, y: forme(np.array([[0., 0], [x, y]]), np.array([0, 2]))
    assert np.abs(barre(1, 0) - barre(0, 1)).max() > 0.1
    np.testing.assert_allclose(forme(np.array([[0., 0], [1, 1]]), np.array([0, 2])),
                               forme(np.array([[1., 1], [0, 0]]), np.array([0, 2])), atol=1e-6)


def test_demande_invalide():
    assert lire_demande({"texte": "a"})["texte"] == "a"
    for mauvais in ({"soin": 2}, {"largeur": float("nan")}):
        with pytest.raises(ValueError):
            lire_demande(mauvais)


def test_une_seule_facon_de_faire_le_x():
    descend, monte = np.array([[0., 1], [.5, .5], [1, 0]]), np.array([[1., 1], [.4, .4], [0, 0]])
    assert traits.x_choisi([descend, monte])
    assert not traits.x_choisi([monte, descend])        # l'autre ordre
    assert not traits.x_choisi([descend, monte[::-1]])  # deuxième barre en montant
    assert not traits.x_choisi([descend, monte + [2, 0]])  # ne se croisent pas


def test_facons_du_groupe_2():
    barre, petite = np.array([[.5, 1.8], [.5, 0]]), np.array([[0., 1], [1, 1]])
    assert traits.t_choisi([barre, petite])
    assert not traits.t_choisi([petite, barre])
    assert not traits.t_choisi([barre, petite + [1, 0]])  # la petite barre ne touche pas la grande
    assert traits.h_choisi([barre]) and not traits.h_choisi([barre[::-1]])
    assert not traits.f_choisi([barre[::-1]])  # pas de boucle
    assert traits.boucle_choisie([barre[::-1]]) and not traits.boucle_choisie([barre])


def test_recoupes():
    a = np.linspace(1, 1 + 2 * np.pi, 41)[:-2]  # passe deux fois au centre
    huit = np.stack([np.sin(2 * a), np.sin(a)], 1)
    assert traits.recoupes(huit) == 1
    assert traits.recoupes(np.array([[0., 0], [1, 1], [2, 0], [3, 1]])) == 0


def test_montees_compte_les_arches():
    trait = lambda *y: np.stack([np.arange(len(y)), np.array(y, float)], 1)
    n, m, v = trait(1, 0, 1, 0), trait(1, 0, 1, 0, 1, 0), trait(1, 0, 1)
    assert traits.montees(n) == "HBH" and traits.montees(m) == "HBHBH"
    assert traits.FACONS["n"]([n]) and not traits.FACONS["n"]([m]) and not traits.FACONS["m"]([n])
    assert traits.FACONS["v"]([v]) and not traits.FACONS["v"]([n])


def test_b_d_p_different_par_la_barre():
    trait = lambda *y: [np.stack([np.arange(len(y)), np.array(y, float)], 1)]
    b, d, p = trait(1.8, 0, .9, 0), trait(.8, 0, 1.8, 0), trait(.9, -1, .9, 0)
    for lettre, bon in zip("bdp", (b, d, p)):
        assert [traits.FACONS[lettre](t) for t in (b, d, p)] == [t is bon for t in (b, d, p)]


def test_progression_suit_les_montees():
    y = [1, .5, 0, .6, 1, .4, 0]
    prog = Progression(1)
    for i, v in enumerate(y):
        prog.avancer(np.array([[0., v]]), np.array([[0., 1.]]), np.array([i == 0]))
    assert prog.e["traits"][0] == 1
    assert prog.e["extremes"][0] == len(traits.montees(np.stack([np.zeros(7), np.array(y)], 1)))


def test_reperes_identiques_en_apprenant_et_en_ecrivant(stylo, monkeypatch):
    """Ce que le réseau perçoit en écrivant doit être ce qu'on lui montre à l'entraînement."""
    vus, pas = [], stylo._pas
    monkeypatch.setattr(stylo, "_pas", lambda x, h, c: (vus.append(x[0, :10].copy()), pas(x, h, c))[1])
    pos, etats = stylo.tracer("a", graine=3)[0]
    x = assembler(stylo, [("a", 0, 1, pos, etats)], np.float64)["x"][:, 0]
    np.testing.assert_allclose(np.array(vus), x, atol=1e-9)


def lettre_courbe(c, y, creux, n=6, bruit=0.0):
    """Un trait en arcs : `creux` règle de quel côté se courbe la montée."""
    a = np.linspace(0, 1, 12)
    descente = np.stack([0 * a, 1 - a], 1)
    montee = np.stack([a, np.sqrt(1 - (1 - a) ** 2) if creux < 0 else 1 - np.sqrt(1 - a ** 2)], 1)
    fin = np.stack([1 + 0 * a, 1 - a], 1)
    pos = np.vstack([descente, montee[1:], fin[1:]]) + bruit
    return exemple(c, 0, pos * [1, y], [0] * (len(pos) - 1) + [2])


def test_controleur():
    n = [lettre_courbe("n", 1 + k / 50, -1) for k in range(6)]
    u = [lettre_courbe("u", 1 + k / 50, 1) for k in range(6)]
    plans = {"n": planifier(n), "u": planifier(u)}
    assert plans["n"]["modeles"][0]["signature"] == plans["u"]["modeles"][0]["signature"] == [3]
    p, e = n[2][3], n[2][4]
    assert juger(plans, "n", p, e, 1, True) == "bon"
    assert juger(plans, "u", p, e, 1, True) != "bon"             # mêmes étapes, mais pas la même forme
    assert juger(plans, "n", p, e, .5, True) == "etape"          # arrêté trop tôt
    assert juger(plans, "n", p, e, 1.5, False) == "etape"        # trop long
    assert juger(plans, "n", p[:18], np.zeros(18, int), .5, False) == "bon"


def test_juge_du_geste():
    n = [(*lettre_courbe("n", 1 + k / 50, -1)[:1], k, *lettre_courbe("n", 1 + k / 50, -1)[2:]) for k in range(6)]
    u = [(*lettre_courbe("u", 1 + k / 50, 1)[:1], k, *lettre_courbe("u", 1 + k / 50, 1)[2:]) for k in range(6)]
    juge = JugeGeste({"n": n, "u": u})
    gribouillis = np.random.default_rng(0).normal(0, 2, (30, 2))
    assert juge.lire([(n[1][3], None), (u[1][3], None), (gribouillis, None)]) == "nu?"


def test_tracer_controle_se_termine(stylo):
    stylo.plans = {"a": {"longueur": 1.0, "min": .9, "max": 1.0, "modeles": []}}  # plan impossible
    for pos, etats in stylo.tracer("ab", graine=1, controle=True):
        assert etats[-1] == 2 and len(pos) == len(etats)
    assert stylo.reprises.tolist() == [12, 0]


def test_z_et_q_gardent_leur_barre():
    z = np.array([[0., 1], [1, 1], [0, 0], [1, 0]])
    barre = np.array([[.2, .5], [.8, .5]])
    assert traits.z_choisi([z, barre])
    assert not traits.z_choisi([z])
    assert not traits.z_choisi([z, barre + [2, 0]])
    assert not traits.q_choisi([z, barre])

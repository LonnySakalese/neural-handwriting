import numpy as np
import pytest

from ecriture import majuscules, traits
from ecriture.ecrire import Plume, ecrire
from ecriture.reseau import Progression, Stylo, assembler
from ecriture.plan import formes, juger, planifier, viser
from ecriture.groupes import GROUPES
from ecriture.lecteur import JugeGeste, forme
from ecriture.signes import ACCENTUEES, CHIFFRES, PONCTUATION, composer, decomposer, poser_accent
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
    assert sorted("".join(GROUPES[:6])) == list("abcdefghijklmnopqrstuvwxyz")
    assert GROUPES[6] == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert set("".join(MOTS[7])) >= set(GROUPES[6])
    assert set("".join(MOTS[8])) == set(CHIFFRES)
    assert set("".join(map(decomposer, "".join(MOTS[9])))) >= set(PONCTUATION)
    for n, mots in MOTS.items():
        assert set("".join(map(decomposer, "".join(mots)))) <= set("".join(GROUPES[:n]) + " ")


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
    assert juge.lire([(n[1][3], None), (u[1][3], None), (gribouillis, None)]) == "nu¤"


def test_tracer_controle_se_termine(stylo):
    stylo.plans = {"a": {"longueur": 1.0, "min": .9, "max": 1.0, "modeles": []}}  # plan impossible
    for pos, etats in stylo.tracer("ab", graine=1, controle=True):
        assert etats[-1] == 2 and len(pos) == len(etats)
    assert stylo.reprises.tolist() == [12, 0]


def test_z_garde_sa_barre():
    z = np.array([[0., 1], [1, 1], [0, 0], [1, 0]])
    barre = np.array([[.2, .5], [.8, .5]])
    assert traits.z_choisi([z, barre])
    assert not traits.z_choisi([z])
    assert not traits.z_choisi([z, barre + [2, 0]])


def test_q_sans_barre():
    q = np.array([[.8, .8], [.2, .9], [0, .4], [.3, 0], [.8, .9], [.8, -.9]])
    barre = np.array([[.5, -.5], [1.1, -.45]])
    assert traits.q_choisi([q]) and not traits.q_choisi([q, barre])
    assert len(traits.sans_barre([q, barre])) == 1
    assert len(traits.sans_barre([q, barre + [3, 0]])) == 2  # ne traverse pas la queue : autre geste


def lettre_z(k=0, haut=0.0, longueur=.6, decale=0.0):
    zigzag = np.array([[0., 1], [1, 1], [.5, .5], [0, 0], [1, 0]]) + [0, decale]
    barre = np.array([[.2, .5 + haut], [.2 + longueur, .5 + haut]]) + [0, decale]
    pos, etats = traits.en_sequence([zigzag * (1 + k / 50), barre * (1 + k / 50)])
    return "z", k, 1, pos, etats


def test_le_deuxieme_trait_vise_le_premier():
    plan = planifier([lettre_z(k) for k in range(6)], accroche=True)
    for decale in (0, .4):  # si le premier trait est trop haut, la cible le suit
        _, _, _, pos, etats = lettre_z(decale=decale)
        fin = np.flatnonzero(etats == traits.LEVE)[0] + 1
        cible = viser(plan, pos[:fin], etats[:fin], np.array([3., 3.]))
        np.testing.assert_allclose(cible, [.2, .5 + decale], atol=.08)
    assert viser(planifier([lettre_z()] * 6), pos[:fin], etats[:fin], np.array([3., 3.])).tolist() == [3, 3]


def test_accroche_verifiee_a_la_fin():
    plans = {"z": planifier([lettre_z(k) for k in range(6)], accroche=True)}
    avis = lambda e: juger(plans, "z", e[3], e[4], 1, True)
    assert avis(lettre_z(2)) == "bon"
    assert avis(lettre_z(2, longueur=.2)) == "etape"  # trop courte, ne traverse pas


def test_le_stylo_se_repose_sur_la_cible(stylo, monkeypatch):
    """Le réseau perçoit la position corrigée, et le saut correspond à ce mouvement."""
    monkeypatch.setattr("ecriture.reseau.viser", lambda plan, pos, etats, point: np.array([.3, .4]))
    stylo.plans = {"a": {"longueur": 100.0, "min": 0, "max": 9, "modeles": [{"signature": [0] * 99, "moyenne": [], "ecart": [], "limite": 9}]}}
    monkeypatch.setattr("ecriture.reseau.juger", lambda *a: "bon")
    vus, pas = [], stylo._pas
    monkeypatch.setattr(stylo, "_pas", lambda x, h, c: (vus.append(x[0, :10].copy()), pas(x, h, c))[1])
    pos, etats = stylo.tracer("a", graine=3, soin=0, controle=True)[0]
    leves = np.flatnonzero(etats[:-1] == traits.LEVE) + 1
    assert len(leves)
    np.testing.assert_allclose(pos[leves], [[.3, .4]] * len(leves))
    x = assembler(stylo, [("a", 0, 1, pos, etats)], np.float64)["x"][:, 0]
    np.testing.assert_allclose(np.array(vus), x, atol=1e-9)


def test_suivi_du_trace(stylo):
    """Le suivi ne change rien au tracé, et permet de le refaire point par point, reprises comprises."""
    stylo.plans = {"a": {"longueur": 1.0, "min": .9, "max": 1.0, "modeles": []}}  # force des reprises
    temoin = stylo.tracer("ba", graine=1, controle=True)
    assert stylo.suivi == []
    dessins = stylo.tracer("ba", graine=1, controle=True, suivre=1)
    for (p, e), (p2, e2) in zip(temoin, dessins):
        np.testing.assert_array_equal(p, p2)
        np.testing.assert_array_equal(e, e2)
    refait = []
    for e in stylo.suivi:
        refait[e["n"]:] = [e["pos"]]
    np.testing.assert_allclose(refait, dessins[1][0])
    assert sum(e["reprise"] for e in stylo.suivi) == stylo.reprises[1] == 12
    d = ecrire(stylo, "b a", graine=1, suivre=0)
    assert d["ecrites"] == "ba" and len(d["suivi"][0]["neurones"]) == 160
    assert ecrire(stylo, "ba", graine=1, suivre=9)["suivi"] == []


def test_plume_choisit_le_bon_reseau():
    petit, grand = Stylo("ab", graine=1), Stylo("AB", graine=2)
    plume = Plume([(petit, "ab"), (grand, "AB")])
    d = plume.tracer("aBbA", graine=4, suivre=1)
    for i, (stylo, lettres, k) in enumerate([(petit, "ab", 0), (grand, "BA", 0), (petit, "ab", 1), (grand, "BA", 1)]):
        np.testing.assert_array_equal(d[i][0], stylo.tracer(lettres, graine=4)[k][0])
    assert np.allclose(plume.suivi[-1]["pos"], d[1][0][-1])
    assert ecrire(plume, "aB é", graine=1)["ecrites"] == "aB"


def test_majuscules_dans_un_ordre_unique():
    barre = lambda x: np.array([[x, 1.5], [x, .7], [x, 0]])
    milieu = np.array([[0., .8], [1, .8]])
    h = majuscules.ranger("H", [barre(0.), milieu, barre(1.)])
    assert h[0][0, 0] == 0 and h[1][0, 0] == 1 and h[2] is milieu
    assert traits.FACONS["H"](h) and not traits.FACONS["H"]([barre(0.), milieu, barre(1.)])
    chapeau, crochet = np.array([[0., 1.5], [1, 1.5]]), np.array([[.6, 1.5], [.6, .2], [.3, 0], [0, .2]])
    assert len(majuscules.ranger("J", [chapeau, crochet])) == 1
    assert not traits.FACONS["I"]([barre(0.) * .6])  # trop petit pour une majuscule


def test_accroche_a_trois_traits():
    def lettre(k, y2=1.45, y3=.8):
        t = [np.array([[0., 1.5], [0, 0]]), np.array([[0., y2], [.8, y2]]), np.array([[0., y3], [.6, y3]])]
        return ("F", k, 1, *traits.en_sequence([x * (1 + k / 50) for x in t]))
    plans = {"F": planifier([lettre(k) for k in range(6)], accroche=True)}
    assert len(plans["F"]["accroche"]) == 2
    _, _, _, pos, etats = lettre(0)
    for n, y in enumerate((1.45, .8)):
        fin = np.flatnonzero(etats == traits.LEVE)[n] + 1
        np.testing.assert_allclose(viser(plans["F"], pos[:fin], etats[:fin], np.array([5., 5.])), [0, y], atol=.06)
    assert juger(plans, "F", *lettre(2)[3:], 1, True) == "bon"
    assert juger(plans, "F", *lettre(2, y3=.2)[3:], 1, True) != "bon"  # barre du milieu trop basse


def test_accents():
    assert [decomposer(c) for c in "éÀçïa€"] == ["e´", "A`", "c,", "i¨", "a", "€"]
    assert all(len(decomposer(c)) == 2 for c in ACCENTUEES)
    i = [np.array([[.5, 1.], [.5, 0]]), np.array([[.5, 1.5]])]
    points = [np.array([[0., 5.]]), np.array([[.4, 5.]])]
    trema = poser_accent(i, points, "¨")
    assert len(trema) == 3 and trema[1][0, 1] > 1.2                     # le point du i a disparu
    np.testing.assert_allclose((trema[1] + trema[2])[0, 0] / 2, .5)      # centré
    cedille = poser_accent([i[0]], [np.array([[.2, .3], [0, -.3]])], ",")[1]
    assert cedille[:, 1].max() < .1                                      # sous la lettre
    d = ecrire(Stylo("e´"), "é´x", graine=1)
    assert d["ecrites"] == "e´" and d["ignores"] == ["x", "´"]


def test_plan_d_un_point():
    point = lambda k: ("." , k, 1, *traits.en_sequence([np.array([[0., .02 * k]])]))
    plans = {".": planifier([point(k) for k in range(6)])}
    assert juger(plans, ".", *point(2)[3:], 0, True) == "bon"


def test_pour_cent():
    assert decomposer("%") == "°/°"
    rond, barre = [np.array([[0., 1], [.2, 1.2]])], [np.array([[1., 1.5], [0, 0]])]
    haut, milieu, bas = composer("°/°", [rond, barre, rond])
    assert milieu is barre[0] and haut[:, 0].mean() < .5 < bas[:, 0].mean() and haut[:, 1].mean() > bas[:, 1].mean()


def test_direct_ecrit_l_entrainement_pour_la_page(tmp_path):
    import json
    from ecriture.direct import Direct, Muet
    d = Direct(1, "ab", "ab", 40, 150, 32, "python -m ecriture.groupes 1", fichier=tmp_path / "direct.json")
    d.nouveau_tour(1, "rapide", 0.002, {"a": 0.5, "b": 0.5})
    d.lot(10, 1.5)
    d.fin_tour(1, 1.2, {"a": 0.5, "b": 1.0}, {}, Stylo("ab"))
    e = json.loads((tmp_path / "direct.json").read_text("utf-8"))
    assert (e["etat"], e["tour"], e["lot"]) == ("apprentissage", 1, 10)
    assert e["historique"][0]["seul"] == {"a": 0.5, "b": 1.0} and set(e["traces"]) == {"a", "b"}
    d.finir("valide", "fini")
    d._sortie()  # déjà fini : l'état reste
    assert json.loads((tmp_path / "direct.json").read_text("utf-8"))["etat"] == "valide"
    assert Muet().fin_tour(1, 2, 3) is None


def test_moments_cles_ponderes(stylo):
    """Lever le stylo, s'arrêter et le saut en l'air comptent davantage ; les pertes affichées ne changent pas."""
    exemples = [exemple("a", 3, [[0, .2], [.1, .3], [.4, 1], [.5, .9]], [0, 1, 0, 2]), exemple("b", 5, [[.1, 1], [0, .5]], [0, 2])]
    simple = assembler(stylo, exemples, np.float64)
    assert "poids_etat" not in simple
    lot = assembler(stylo, exemples, np.float64, moments=5)
    assert lot["poids_etat"][:, 0].tolist() == [1, 5, 1, 5] and lot["poids_etat"][:, 1].tolist() == [1, 5, 0, 0]
    assert lot["poids_geste"][:, 0].tolist() == [1, 1, 5, 1]  # le saut vers le deuxième trait
    assert stylo.perte(lot, False)[:2] == stylo.perte(simple, False)[:2]
    double = simple | {"poids_etat": 2 * simple["masque"], "poids_geste": 2 * simple["masque"]}
    g1, g2 = stylo.perte(simple)[2], stylo.perte(double)[2]
    assert all(np.allclose(2 * g1[k], g2[k]) for k in g1)


def test_apostrophe_et_accent_aigu_meme_trait():
    from ecriture.lecteur import reconnu
    assert reconnu("'", "´") and reconnu("´", "'") and reconnu("a", "a")
    assert not reconnu("'", ",") and not reconnu("a", "o")



def test_indications_8_et_0():
    from ecriture.indications import boucles_du_8, respecte
    a = np.linspace(0, 2 * np.pi, 60)
    haut = np.c_[np.sin(a) * .4, 2.0 + .4 - np.cos(a) * .4]   # petite boucle, du croisement (y=2) vers le haut
    bas = np.c_[-np.sin(a) * .6, 2.0 - .6 + np.cos(a) * .6]   # grosse boucle, du croisement vers le bas
    huit = [np.vstack([haut[:45], bas[15:], haut[45:]])]
    assert boucles_du_8(huit) == pytest.approx(1.5, abs=0.15) and respecte("8", huit)
    assert not respecte("8", [np.c_[np.sin(a) * .6, np.cos(a)]])        # un 0 : pas de croisement
    assert not respecte("0", [np.c_[np.sin(a) * .6, 1 - np.cos(a) * .6]])  # un cercle : pas ovale
    assert not respecte("0", [np.c_[np.sin(a) * .2, 1 - np.cos(a) * .7]])  # trop étroit
    assert respecte("0", [np.c_[np.sin(a) * .45, 1 - np.cos(a) * .7]])  # ovale : 1,4 / 0,9
    assert respecte("5", [np.zeros((2, 2))])                              # pas d'indication


def test_indications_minuscules():
    from ecriture.indications import respecte
    a = np.linspace(0, 2 * np.pi, 60)
    o = np.c_[np.sin(a) * .5, 1 - np.cos(a) * .5]
    assert respecte("o", [o])
    assert not respecte("o", [np.vstack([o, [[.3, .1], [.6, .2], [.9, .3]]])])   # une queue qui sort de la boucle
    droit = np.c_[np.zeros(20), np.linspace(1, -1, 20)]
    assert respecte("p", [droit]) and not respecte("p", [np.c_[np.linspace(0, .8, 20), np.linspace(1, -1, 20)]])
    assert respecte("x", [droit, droit]) and not respecte("x", [droit])
    s_propre = np.c_[np.cos(np.linspace(0, 3, 30)) * np.linspace(1, -1, 30), np.linspace(1, 0, 30)]
    assert respecte("s", [s_propre]) and not respecte("s", [np.vstack([s_propre, [[-1, .5], [1, .2]]])])


def test_virages_au_milieu_d_un_s(stylo):
    from ecriture.reseau import virages
    t = np.linspace(0, 1, 40)
    s_forme = np.c_[np.sin(2 * np.pi * t) * .5, -t * 2]          # tourne d'un côté, puis de l'autre
    cercle = np.c_[np.sin(2 * np.pi * t) * .5, np.cos(2 * np.pi * t) * .5]
    lot = assembler(stylo, [exemple("a", 1, s_forme, [0] * 39 + [2]), exemple("b", 1, cercle, [0] * 39 + [2])], np.float64,
                    moments=5, avec_virages=True)
    v = virages(lot["y"], lot["etat"], lot["masque"])
    assert 18 <= np.flatnonzero(v[:, 0]).mean() <= 23      # au milieu du S
    assert v[:, 1].sum() == 0                                # un cercle ne change jamais de sens
    assert lot["poids_geste"][:, 0].max() == 5


def test_carnet_anglais_suit_le_francais():
    """Le carnet anglais a les mêmes fiches, dans le même ordre, avec les mêmes statuts et les mêmes tableaux."""
    import json
    from pathlib import Path
    dossier = Path(__file__).parent.parent / "ecriture"
    fr = json.loads((dossier / "carnet.json").read_text("utf-8"))
    en = json.loads((dossier / "carnet.en.json").read_text("utf-8"))
    assert [(x["id"], x["statut"]) for x in fr["experiences"]] == [(x["id"], x["statut"]) for x in en["experiences"]]
    for a, b in zip(fr["experiences"], en["experiences"]):
        assert set(a) == set(b), a["id"]
        if "resultats" in a:
            assert len(a["resultats"]["lignes"]) == len(b["resultats"]["lignes"]), a["id"]


def test_mise_en_page_pose_les_caracteres_sur_la_ligne():
    """`poser` : un seul bloc décalé (et ! ? mis à la hauteur d'une majuscule) ; g et la virgule ne bougent pas."""
    import numpy as np
    from ecriture.ecrire import HAUTEURS, poser
    point, barre = np.array([[0.1, -0.5]]), np.array([[0.0, 1.6], [0.1, 0.0]])
    pose = poser("!", [barre, point], [barre, point])
    tout = np.vstack(pose)
    assert np.isclose(tout[:, 1].min(), 0) and np.isclose(tout[:, 1].max(), HAUTEURS["!"])
    assert np.isclose(pose[1][0, 1], 0)                                   # le point est sur la ligne
    a = [np.array([[0.0, 0.2], [1.0, 1.2]])]
    assert np.allclose(poser("a", a, a)[0], [[0.0, 0.0], [1.0, 1.0]])      # décalé, pas déformé
    g = [np.array([[0.0, -1.0], [1.0, 1.0]])]
    assert poser("g", g, g) is g and poser(",", g, g) is g


def test_mesure_de_la_page():
    """`page.mesures` : 0 pour des lettres parfaitement régulières ; l'écart de ligne suit le décalage des caractères posés."""
    import numpy as np
    from ecriture.page import mesures
    o = [np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]])]
    l = [np.array([[0.0, 0.0], [0.2, 2.0]])]
    regulier = mesures([("o", o), ("a", o), ("l", l), ("h", l)])
    assert all(np.isclose(v, 0) for v in regulier.values())
    decale = mesures([("o", o), ("a", [o[0] + [0, 0.2]]), ("l", l), ("h", l)])
    assert np.isclose(decale["ligne"], np.std([0, 0.2, 0, 0])) and np.isclose(decale["taille"], 0)
    assert mesures([("g", [o[0] - [0, 3]]), ("o", o), ("a", o), ("l", l)])["ligne"] == 0   # g ne compte pas pour la ligne


def test_empreinte_de_style_apprise_sans_toucher_au_reseau(stylo):
    """Apprendre une écriture ne change aucun poids : seule une empreinte neuve est cherchée, et elle explique mieux."""
    from ecriture.style import apprendre_empreinte, perte_avec
    avant = {k: v.copy() for k, v in stylo.p.items()}
    lettres = [exemple("a", 0, [[0, .2], [.3, .9], [.6, .1], [.7, .5]], [0, 0, 0, 2]), exemple("b", 0, [[0, 1], [.1, 0], [.4, .3]], [0, 0, 2])]
    e = apprendre_empreinte(stylo, lettres, tours=40)
    for k in avant:
        assert np.array_equal(stylo.p[k], avant[k]), k
    assert e.shape == (stylo.p["S"].shape[1],)
    assert perte_avec(stylo, lettres, e) < perte_avec(stylo, lettres, stylo.p["S"].mean(0))


def test_lettres_de_la_page_mises_comme_uji():
    """Pixels de la page (y vers le bas) -> lettre posée sur la ligne, hauteur des petites lettres = 1."""
    from ecriture.style import exemples_depuis
    guides = {"ligne": 200, "x": 140}
    o = [[[30 + 20 * np.cos(t), 170 + 30 * np.sin(t)] for t in np.linspace(0, 6.2, 30)]]   # un o entre les deux lignes
    ex = exemples_depuis({"o": [o, o]}, guides)
    assert [e[0] for e in ex] == ["o", "o"] and [e[2] for e in ex] == [1, 2]
    pos = ex[0][3]
    assert pos[:, 1].min() == pytest.approx(0, abs=0.05) and pos[:, 1].max() == pytest.approx(1, abs=0.05)
    assert ex[0][4][-1] == traits.FIN


def test_style_d_une_ecriture_inconnue_ou_piegee():
    from ecriture.groupes import PERSONNE
    from ecriture.style import style_de

    class Plume1:
        stylos = [None]
    for nom in (None, "inconnue-xyz", "../../secret", "A B"):
        assert style_de(Plume1, nom) == PERSONNE
    with pytest.raises(ValueError):
        lire_demande({"texte": "a", "ecriture": "../x"})
    assert lire_demande({"texte": "a", "ecriture": "moi"})["ecriture"] == "moi"


def test_mesures_du_geste_d_une_phrase():
    """Deux mots écrits à la main (en pixels, avec l'heure) : espaces, relevés, temps et pente se mesurent."""
    from ecriture.geste import mesurer
    t0, u = 1.7e12, 30.0

    def boucle(x0, t):   # une lettre ronde posée sur la ligne (y = 100), haute d'un guide, penchée à droite
        a = np.linspace(0, 2 * np.pi, 40)
        return [[x0 + 8 * np.cos(v) + 6 * np.sin(v) + 6, 100 - u / 2 - (u / 2) * np.sin(v), t + 10 * i, .5] for i, v in enumerate(a)]
    traits = [boucle(0, t0), boucle(25, t0 + 700), boucle(90, t0 + 1400), boucle(115, t0 + 2100)]
    r = mesurer(traits, "oo oo", ligne=100, unite=u)
    assert r["releves_par_lettre"] == pytest.approx(3 / 4)
    assert r["releve"] == pytest.approx(310)
    assert r["duree"] == pytest.approx(2.49, abs=0.01)
    assert r["espace_mots"] > 3 * r["espace_lettres"]
    assert abs(r["ligne"]) < 0.1 and r["taille"] == pytest.approx(1, abs=0.15)
    # sans l'heure réelle (premiers enregistrements) : pas de relevés ni de durée, le reste oui
    vieux = [[[x, y, t - t0, p] for x, y, t, p in tr] for tr in traits]
    r2 = mesurer(vieux, "oo oo", ligne=100, unite=u)
    assert r2["releve"] is None and r2["duree"] is None and r2["duree_trait"] == pytest.approx(390)


def test_rien_ne_se_perd_en_enregistrant(tmp_path, monkeypatch):
    """Un enregistrement qui perd un essai garde d'abord l'ancien fichier dans archives/ ; les places des essais restent."""
    import json
    from ecriture import style
    monkeypatch.setattr(style, "DOSSIER_STYLES", tmp_path)
    plein = {"lettres": {"a": [[[[1, 2, 3, 0.5]]], [[[4, 5, 6, 0.5]]]]}, "phrases": {"0-0": {"texte": "x", "traits": [[[1, 1, 1, 0.5]]]}}}
    style.sauver_donnees("moi", plein)
    assert not (tmp_path / "archives").exists()
    style.sauver_donnees("moi", {"lettres": {"a": [[], [[[4, 5, 6, 0.5]]]]}, "phrases": {}})
    garde = json.loads((tmp_path / "moi.donnees.json").read_text("utf-8"))
    assert garde["lettres"]["a"][0] == [] and garde["lettres"]["a"][1]   # la 2e fois reste à sa place
    archives = list((tmp_path / "archives").glob("moi-*.json"))
    assert len(archives) == 1 and "0-0" in json.loads(archives[0].read_text("utf-8"))["phrases"]


def test_allure_penche_et_ondule_sans_changer_les_formes():
    """L'allure incline chaque groupe autour de sa ligne et le fait monter ou descendre ; même graine, même page."""
    plume = Plume([(Stylo("ab", precision=np.float64), "ab")])
    sans = ecrire(plume, "ab ba", graine=3, controle=False, largeur=200)
    droite = {"pente": 0.0, "ondulation": 0.0, "derive": 0.0, "liaison": 1.0}
    assert ecrire(plume, "ab ba", graine=3, controle=False, largeur=200, allure=droite)["traits"] == sans["traits"]
    penche = ecrire(plume, "ab ba", graine=3, controle=False, largeur=200, allure={**droite, "pente": 20.0})
    for a, b in zip(sans["traits"], penche["traits"]):
        a, b = np.array(a), np.array(b)
        assert np.allclose(a[:, 1], b[:, 1])                       # même hauteur
        assert np.allclose(np.diff(b[:, 0]) - np.diff(a[:, 0]), -np.tan(np.radians(20)) * np.diff(a[:, 1]), atol=2e-3)
    vague = {**droite, "ondulation": 0.3}
    assert ecrire(plume, "ab ba", graine=3, controle=False, largeur=200, allure=vague)["traits"] == \
        ecrire(plume, "ab ba", graine=3, controle=False, largeur=200, allure=vague)["traits"]


def test_decoupe_une_phrase_en_caracteres():
    """Des lettres bien séparées, deux mots : chaque trait va au bon caractère, sans lire la réponse."""
    import json
    from ecriture.decoupe import FICHIER_LARGEURS, Modele, decouper_dp, normaliser
    modele = Modele(json.loads(FICHIER_LARGEURS.with_name("decoupe.json").read_text("utf-8")))
    a = np.linspace(0, 2 * np.pi, 30)
    rond = np.c_[0.5 + 0.5 * np.sin(a), 0.5 + 0.5 * np.cos(a)]        # un « o » d'un x de haut
    baton = np.c_[np.zeros(15), np.linspace(1, 0, 15)]                # un « i » sans point
    x, traits, attendu = 0.0, [], []
    for k, c in enumerate("oi oo"):
        if c == " ":
            x += 1.4
            continue
        t = (rond if c == "o" else baton) + [x, 0]
        traits.append(t * 40 + [100, 300])
        attendu.append(k)
        x += (1.0 if c == "o" else 0.0) + 0.35
    trouves = decouper_dp(normaliser(traits), "oi oo", modele)
    assert [int(np.bincount(t).argmax()) for t in trouves] == attendu


def test_reseau_de_phrases_suit_le_texte():
    """Les points remis plus tard ne font pas reculer le texte ; le réseau apprend et écrit sans perdre sa place."""
    import torch
    from ecriture.phrases import Phrases, ecrire, mettre_en_lot, sequence
    traits = [np.c_[np.linspace(0, 1, 6), np.zeros(6)], np.c_[np.linspace(1.3, 2, 5), np.zeros(5)], np.array([[0.5, 1.5]])]
    numeros = [np.array([0, 0, 0, 1, 1, 1]), np.array([3, 3, 3, 3, 3]), np.array([0])]   # le point du i revient au début
    p, k = sequence(traits, numeros, "ab c")
    assert p.shape == (12, 3) and p[:, 2].sum() == 3 and list(k) == [0, 0, 0, 1, 1, 1, 3, 3, 3, 3, 3, 3]
    torch.manual_seed(0)
    modele = Phrases(list("abc"), [10, 12])
    lot = mettre_en_lot(modele, [("ab c", 10, p, k), ("ab c", 12, p, k)], {10: 0, 12: 1})
    assert lot[5][0].tolist() == [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]     # passer à la lettre suivante
    assert lot[3][0, 3].item() == modele.index[" "]                         # après le b vient une espace : le mot finit
    assert np.allclose(lot[4][0, :4], [0, 0.05, 0.1, 0])                     # depuis quand la lettre en cours a commencé
    opt = torch.optim.Adam(modele.parameters(), 1e-2)
    avant = modele.perte(lot)[0].item()
    for _ in range(20):
        opt.zero_grad(); modele.perte(lot)[0].backward(); opt.step()
    assert modele.perte(lot)[0].item() < avant
    traits = ecrire(modele, "ab c", modele.style.weight[0], graine=1, par_lettre=10)
    assert 0 < sum(map(len, traits)) <= 30


def test_style_d_une_personne_nouvelle_reseau_fige():
    """Seule l'empreinte bouge ; elle rend les phrases de la personne plus probables ; les traits se reconstruisent."""
    import torch
    from ecriture.phrases import Phrases, apprendre_style, empreinte_moyenne, sequence, traits_de, vraisemblance
    traits = [np.c_[np.linspace(0, 1, 6), np.zeros(6)], np.c_[np.linspace(1.3, 2, 5), np.full(5, 0.5)]]
    p, k = sequence(traits, [np.array([0, 0, 0, 1, 1, 1]), np.array([3, 3, 3, 3, 3])], "ab c")
    assert np.allclose(traits_de(p)[1], traits[1]) and len(traits_de(p)) == 2
    torch.manual_seed(0)
    modele = Phrases(list("abc"), [10, 12])
    avant = {n: w.clone() for n, w in modele.state_dict().items()}
    e = apprendre_style(modele, [("ab c", p, k)], pas=30, vitesse=0.1)
    assert all(torch.equal(w, avant[n]) for n, w in modele.state_dict().items())   # réseau figé
    assert vraisemblance(modele, [("ab c", p, k)], e) < vraisemblance(modele, [("ab c", p, k)], empreinte_moyenne(modele))


def test_style_en_clair_vient_des_mesures():
    """Le style « en clair » : 7 mesures de forme -> empreinte, sans aucun apprentissage pour une personne nouvelle."""
    import torch
    from ecriture.geste import FORME
    from ecriture.phrases import Phrases, mettre_en_lot, normer, sequence, style_clair
    traits = [np.c_[np.linspace(0, 1, 6), np.zeros(6)], np.c_[np.linspace(1.3, 2, 5), np.full(5, 0.5)]]
    p, k = sequence(traits, [np.array([0, 0, 0, 1, 1, 1]), np.array([3, 3, 3, 3, 3])], "ab c")
    torch.manual_seed(0)
    modele = Phrases(list("abc"), [10], clair=True)
    assert modele.style is None and modele.norme.shape == (2, len(FORME))
    mesures = np.array([[1.0] * len(FORME), [np.nan] + [3.0] * (len(FORME) - 1)])
    assert np.allclose(normer(np.stack([np.zeros(len(FORME)), np.ones(len(FORME))]), mesures), [1.0] + [2.0] * (len(FORME) - 1))
    lot = mettre_en_lot(modele, [("ab c", 10, p, k)], lambda texte, q: np.ones(len(FORME), np.float32))
    assert lot[6].dtype == torch.float32 and lot[6].shape == (1, len(FORME))
    opt = torch.optim.Adam(modele.parameters(), 3e-3)
    avant = modele.perte(lot)[0].item()
    for _ in range(30):
        opt.zero_grad(); modele.perte(lot)[0].backward(); opt.step()
    assert modele.perte(lot)[0].item() < avant
    assert style_clair(modele, mesures).shape == (32,)

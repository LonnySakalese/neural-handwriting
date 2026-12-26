import io
import pickle
import string

import numpy as np
import pytest

from ecriture import brush, liaisons
from ecriture.ecrire import ecrire
from ecriture.reseau import Stylo


@pytest.fixture
def lieur():
    s = Stylo(string.ascii_lowercase)
    s.plans = {"paires": ["ee", "le", "el"], "ecart": {c: [0.5, 0.2, 0.2] for c in "el"}, "angle": 30.0}
    return s


BOUCLE = np.array([[0, .5], [.15, .5], [.3, .5], [.45, .55], [.55, .65], [.6, .8], [.4, .95], [.1, .7], [0, .4], [.2, .05], [.6, .1], [.8, .2]])


def test_un_pickle_piege_est_refuse():
    class Piege:
        def __reduce__(self):
            return print, ("exécuté",)
    with pytest.raises(pickle.UnpicklingError):
        brush.LecteurSur(io.BytesIO(pickle.dumps(Piege()))).load()


def test_redresser_pose_les_lettres_sur_la_ligne():
    corps = lambda x: [[x, 60, 0], [x + 5, 80, 0], [x + 5, 100, 0], [x + 9, 80, 1]]
    points = np.c_[np.array(corps(0) + corps(20), float), [0] * 4 + [1] * 4]
    (_, _, xy, leve, lettre), = brush.redresser([("en", 3, points)])
    assert xy[:, 1].min() == 0 and xy[:, 1].max() == 1
    assert leve.tolist() == [False, False, False, True] * 2 and lettre.tolist() == [0] * 4 + [1] * 4


def test_extraire_ignore_les_lettres_non_liees():
    t = np.linspace(0, 1, 30)
    e = np.c_[t, 1 - t], np.c_[1 + t, t]  # descend jusqu'à la ligne, puis remonte
    xy, lettre = np.vstack(e), np.repeat([0, 1], 30)
    leve = np.zeros(60, bool)
    (a, b, _, chemin, creux, *_), = liaisons.extraire([("le", 0, xy, leve, lettre)], "l", "e")
    assert (a, b) == ("l", "e") and chemin[creux, 1] == chemin[:, 1].min()
    leve[29] = True
    assert liaisons.extraire([("le", 0, xy, leve, lettre)], "l", "e") == []


def test_on_entre_dans_le_e_la_ou_il_monte():
    entree = liaisons.entrer("e", BOUCLE, 0.1)
    assert liaisons.angle(entree[1] - entree[0], [1, 0]) >= liaisons.ENTREE
    assert entree[-1].tolist() == BOUCLE[-1].tolist()


def test_on_entre_dans_le_n_par_sa_pointe():
    n = np.array([[0, .8], [.02, .9], [.03, .6], [.03, .3], [.03, 0]])
    assert liaisons.entrer("n", n, 0.1)[0].tolist() == [.02, .9]


def test_sortie_ni_trop_haute_ni_sous_la_ligne():
    base = [[0, 1], [0, .8], [0, .6], [0, .3], [.3, .05]]
    fin = lambda *suite: liaisons.sortir(np.array(base + list(suite)))[-1].tolist()
    assert fin([.4, .07], [.5, .2], [.6, .5]) == [.4, .07]
    assert fin([.5, -.1], [.7, -.2]) == [.3, .05]
    assert liaisons.sortir(np.array(base[:4] + [[0, .2], [0, .05]]))[-1].tolist() == [0, .2]  # raide : on tourne plus haut


def test_la_cible_respecte_les_pentes():
    raide, douce, descend = [.6, .8], [.8, .6], [.5, -.8]
    assert liaisons.possible(2.0, 0.3, raide, douce) < 0.7      # la main monte déjà : elle ne peut pas aller si loin
    assert liaisons.possible(0.0, 0.3, raide, douce) > 0.1      # ni monter plus raide que ses deux bouts
    assert liaisons.possible(2.0, 0.3, descend, douce) == 2.0   # elle descend : elle a la place de tourner


def test_meme_entree_en_apprenant_et_en_ecrivant(lieur, monkeypatch):
    q = liaisons.demande("l", "e", 0.1, [1, 0], 0.5, [1, 1], 0.3, 0.6)
    chemin, = liaisons._tracer(lieur, [q], 0.8, np.random.default_rng(1))
    vus, pas = [], lieur._pas
    monkeypatch.setattr(lieur, "_pas", lambda x, h, c: (vus.append(x[0, :10]), pas(x, h, c))[1])
    liaisons._tracer(lieur, [q], 0.8, np.random.default_rng(1))
    x = liaisons.assembler(lieur, [(q, chemin)])["x"][:, 0]
    np.testing.assert_allclose(x, np.array(vus)[:len(x)], atol=1e-5)


def test_lier_garde_la_ligne_et_n_attache_que_les_paires_apprises(lieur):
    lettres = [(c, [BOUCLE + 0]) for c in "eele"] + [("x", [BOUCLE + 0])]
    groupes = liaisons.lier(lieur, lettres, graine=1)
    assert [len(g) for g in groupes] == [1, 1]          # « eele » d'un seul trait, puis x
    assert groupes[0][0][-1, 1] == pytest.approx(BOUCLE[-1, 1])   # la dernière lettre n'est ni montée ni descendue
    assert np.hypot(*np.diff(groupes[0][0], axis=0).T).max() < 0.6  # aucun saut


def test_ecrire_en_attache(lieur):
    stylo = Stylo("elx")
    seules, liees = ecrire(stylo, "ele ele", graine=1), ecrire(stylo, "ele ele", graine=1, lieur=lieur)
    assert len(liees["traits"]) <= len(seules["traits"])
    assert liees["ecrites"] == seules["ecrites"] and liees["lignes"] == 1


def test_le_creux_apres_un_v_n_est_pas_le_bas_du_v():
    v = np.r_[np.linspace(1, 0, 10), np.linspace(0, 1, 11)[1:]]                   # descend, remonte : la lettre finit en haut
    y = np.r_[v, np.linspace(.9, .5, 5), np.linspace(.6, .9, 4)]                  # puis un petit creux vers la suivante
    chemin = np.c_[np.arange(len(y)) * .05, y]
    assert liaisons.creux_haut(chemin, 21) == (19, 24)
    assert liaisons.creux_haut(chemin, 9) == (None, None)


def test_une_liaison_partie_du_haut_peut_redescendre(lieur):
    lieur.p["bv"][-1] = -50  # il ne décide jamais de s'arrêter : seule la hauteur peut l'arrêter
    q = liaisons.demande("v", "e", 1.0, [1, 0], 0.5, [1, 1], 0.1, 0.6)
    assert all(len(liaisons._tracer(lieur, [q], 0.8, np.random.default_rng(g))[0]) > 2 for g in range(5))


def test_les_liens_joignent_les_lettres(lieur):
    g, = liaisons.attacher(lieur, [(c, [BOUCLE + 0]) for c in "ele"], graine=1)
    assert len(g["liens"]) == 2 and all(0 < a < b < len(g["corps"]) for a, b in g["liens"])


def test_le_journal_garde_les_mesures(tmp_path, monkeypatch):
    monkeypatch.setattr(liaisons, "JOURNAL", tmp_path / "j.json")
    liaisons.noter(numero=3, phase="apprentissage")
    liaisons.noter(phase="examen")
    d = liaisons.json.loads((tmp_path / "j.json").read_text("utf-8"))
    assert (d["numero"], d["phase"]) == (3, "examen")


def _exemple(b="e"):
    c = np.c_[np.arange(9) * .05, .1 + np.arange(9) * .04]
    return liaisons.demande("l", b, .1, [1, 0], c[-1, 1], [1, 1], .1, c[-1, 0]), c


def test_l_erreur_montree_est_celle_de_l_entrainement(lieur):
    from ecriture import dedans
    q, c = _exemple()
    points = dedans.regarder(lieur, q, c)
    vraie = sum(lieur.perte(liaisons.assembler(lieur, [(q, c)]), gradients=False)[:2])
    assert np.mean([p["erreur"] for p in points]) == pytest.approx(vraie, abs=1e-4)


def test_le_pas_au_ralenti_est_un_vrai_pas(lieur):
    from ecriture import dedans
    from ecriture.groupes import Entraineur
    exemples = [_exemple(), _exemple("l")]
    temoin, suivi = (Entraineur(Stylo(string.ascii_lowercase), 0) for _ in range(2))
    perte = temoin.corriger(liaisons.assembler(temoin.stylo, exemples), .002)
    vue, d = dedans.pas_au_ralenti(suivi, exemples, .002)
    assert vue == perte
    for k, v in temoin.stylo.p.items():
        np.testing.assert_array_equal(v, suivi.stylo.p[k])
    nom, i, j, avant, gradient, apres = d["poids"][0]
    lire = lambda t: np.atleast_2d(t[nom].T).T[i, j]
    assert lire(suivi.gradient) == gradient and lire(suivi.stylo.p) == apres != avant
    liaisons.json.dumps(dedans.simple(d))


def test_les_poids_gardes_se_relisent(lieur, tmp_path, monkeypatch):
    from ecriture import dedans
    monkeypatch.setattr(dedans, "POIDS", tmp_path)
    parties = dedans.garder_poids(lieur, 2)
    lus, n = np.fromfile(tmp_path / "tour_2.bin", "<i2"), 0
    for nom, l, h, echelle in parties:
        np.testing.assert_allclose(lus[n:n + l * h] * echelle, lieur.p[nom].ravel(), atol=echelle)
        n += l * h
    assert n == len(lus) == sum(v.size for v in lieur.p.values())


def test_le_creux_vise_est_dans_l_entree_et_dans_la_note(lieur):
    q = liaisons.demande("v", "e", 1.0, [1, 0], 0.5, [1, 1], 0.1, 0.6, creux=0.4)
    assert liaisons.percevoir([q], np.zeros((1, 2)), np.array([[0, 1.0]]))[0, 2] == pytest.approx(0.4)
    bas, juste = (np.array([[0, 1], [.2, y], [.5, .42], [.6, .5]]) for y in (.1, .4))
    q["d1"] = liaisons.direction(juste[-1] - juste[-3])
    assert liaisons.ecart(lieur, q, juste) <= 1 < liaisons.ecart(lieur, q, bas)


def test_cacher_une_information_ignoree_ne_change_rien(lieur):
    from ecriture import dedans
    lot = liaisons.assembler(lieur, [_exemple(b) for b in "elelel"])
    avant = lot["x"].copy()
    lieur.p["W"][3] = 0  # il ne regarde plus la place à laisser
    d = dedans.influence(lieur, lot)
    assert d["la place à laisser"] == pytest.approx(0, abs=1e-6) and abs(d["son dernier mouvement"]) > 1e-6
    assert len(d) == 9 and np.isfinite(list(d.values())).all()
    np.testing.assert_array_equal(lot["x"], avant)


def test_un_rond_garde_son_point_de_depart():
    a = np.array([[.6, .85], [.4, .98], [.1, .8], [0, .4], [.3, 0], [.6, .5]])
    assert liaisons.entrer("a", a, .1)[0].tolist() == [.6, .85]
    assert liaisons.genre("v", "a") == "haut ronde" and liaisons.genre("n", "a") == "a"


def test_on_aborde_le_c_par_le_dos_et_il_reste_entier():
    c = np.array([[.8, .8], [.6, .95], [.4, .9], [.15, .7], [0, .4], [.1, .1], [.4, 0], [.8, .15]])
    e = liaisons.entrer("c", c, .1)
    assert e[0].tolist() == [.15, .7] and e[-len(c):].tolist() == c.tolist()
    assert e[1, 1] > e[0, 1]  # il monte vers le crochet avant de revenir


def test_une_grande_lettre_est_etiree_sans_perdre_son_creux():
    y = np.r_[np.linspace(.3, 0, 6), np.linspace(.05, 1.4, 25)]
    chemin = liaisons.regulier(np.c_[np.linspace(0, .5, 31), y])
    creux = int(chemin[:, 1].argmin())
    hauteurs, r = {"h": (1.9, .1)}, np.random.default_rng(0)
    faits = [e for _ in range(40) for e in [liaisons.couper(("n", "h", 1, chemin, creux, .5, 0, 0), r, hauteurs)] if e]
    assert faits and all(len(c) <= liaisons.POINTS_MAX for _, c in faits)
    assert max(q["y1"] for q, _ in faits) > 1.8 and min(q["y1"] for q, _ in faits) >= 1.4 - 2 * liaisons.PAS

"""Lance la page : python -m ecriture.serveur, puis http://127.0.0.1:8766"""
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from ecriture.bilan import BILANS_ESSAIS, NOM_ESSAI
from ecriture.direct import FICHIER as FICHIER_DIRECT
from ecriture.ecrire import SOIN_PAGE, Plume, ecrire
from ecriture.groupes import DOSSIER, MAJUSCULES
from ecriture.liaisons import JOURNAL, MOTS as MOTS_LIES
from ecriture.reseau import Stylo
from ecriture.signes import ACCENTS, ACCENTUEES, decomposer
from ecriture.geste import MESURES as MESURES_GESTE, allure_de, comparer as comparer_geste, enregistrer_allure, mesurer as mesurer_geste
from ecriture.style import DOSSIER_STYLES, NOM as NOM_ECRITURE, _traits, apprendre_ecriture, ecritures, enregistrer, exemples_depuis, sauver_donnees, style_de

PORT = 8766
SITE = Path(__file__).with_name("site")
FICHIERS = {"/": ("accueil.html", "text/html"), "/ecrire": ("ecrire.html", "text/html"), "/notes": ("notes.html", "text/html"),
            "/reseau": ("reseau.html", "text/html"), "/comment": ("comment.html", "text/html"),
            "/entrainement": ("entrainement.html", "text/html"), "/carnet": ("carnet.html", "text/html"), "/morpion": ("morpion.html", "text/html"), "/morpion-entrainement": ("morpion-entrainement.html", "text/html"),
            "/liaisons": ("liaisons.html", "text/html"), "/mon-ecriture": ("mon-ecriture.html", "text/html"),
            "/phrases": ("phrases.html", "text/html"),
            "/style.css": ("style.css", "text/css"), "/commun.js": ("commun.js", "text/javascript"),
            "/langue.js": ("langue.js", "text/javascript")}
MOTS = {1: ["ixia", "oxo", "axio"], 2: ["filet", "halte", "taxi"],
        3: ["glace", "jolis", "cageots"],
        4: ["wagon", "vitamine", "maman"],
        5: ["bordure", "parapluie", "drap"],
        6: ["kayak", "quiz", "quinze"],
        7: ["PORTEZ CE VIEUX WHISKY", "AU JUGE BLOND QUI FUME", "Zoe Max Clown"],
        8: ["12345", "67890", "2026"],
        9: ["Où est Noël ? Là, ça gèle !", "L'été : 12,5 % (ou \"34\") ; 60 €.", "É-À Ç Ê 7890 forêt"]}  # mots du test à l'œil, avec les seules lettres déjà apprises


def dernier_groupe():
    """(numéro, plume, lettres apprises) du dernier groupe validé par le lecteur, ou None."""
    numeros = [int(f.stem[7:]) for f in DOSSIER.glob("groupe_*.npz")]
    if not numeros:
        return None
    minuscules = [n for n in numeros if n < MAJUSCULES]
    garder = ([max(minuscules)] if minuscules else []) + [n for n in numeros if n >= MAJUSCULES]
    fiches = {n: json.loads((DOSSIER / f"groupe_{n}.json").read_text("utf-8")) for n in garder}
    plume = Plume([(Stylo.charger(DOSSIER / f"groupe_{n}.npz"), fiches[n]["lettres"]) for n in garder])
    return max(numeros), plume, plume.alphabet, notes_examen(fiches.values())


def notes_humaines():
    """La note de vraies personnes avec les mêmes juges (python -m ecriture.humains), lue à chaque fois."""
    try:
        return {c: v["reussite"] for c, v in json.loads((DOSSIER / "humains.json").read_text("utf-8"))["caracteres"].items()}
    except (OSError, ValueError, KeyError):
        return {}


def page_entiere():
    """La régularité de la page entière (python -m ecriture.page), lue à chaque fois ; None si pas encore mesurée."""
    try:
        return json.loads((DOSSIER / "page.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None


def notes_examen(fiches):
    """Notes de l'examen de chaque caractère : réseau seul, et avec contrôleur."""
    notes = {"seul": {}, "controle": {}}
    for f in fiches:
        notes["seul"].update(f.get("seul", {}))
        notes["controle"].update(f.get("examen", {}))
    return notes


def dernieres_liaisons():
    """(numéro, réseau) du dernier groupe de liaisons validé, ou (0, None)."""
    numeros = [int(f.stem[9:]) for f in DOSSIER.glob("liaisons_*.npz")]
    return (max(numeros), Stylo.charger(DOSSIER / f"liaisons_{max(numeros)}.npz")) if numeros else (0, None)


def lire_demande(d):
    """Vérifie une demande. Lève ValueError ou TypeError si elle est invalide."""
    soin, largeur = float(d.get("soin", SOIN_PAGE)), float(d.get("largeur", 40))
    if not (0 <= soin <= 1 and 5 <= largeur <= 200):
        raise ValueError("réglage")
    suivre = d.get("suivre")
    ecriture = d.get("ecriture")
    if ecriture is not None and not NOM_ECRITURE.fullmatch(str(ecriture)):
        raise ValueError("écriture")
    return {"texte": str(d.get("texte", ""))[:600], "ecriture": ecriture, "attache": d.get("attache") is True, "soin": soin, "largeur": largeur,
            "graine": abs(int(d.get("graine", 0))), "suivre": None if suivre is None else abs(int(suivre)),
            "controle": d.get("controle", True) is not False}


MODELE_PHRASES = Path(__file__).with_name("modeles") / "phrases.pt"
_PHRASES = {"date": None, "modele": None, "epoque": 0}


def suivi_phrases():
    """Où en est l'entraînement du réseau de phrases (page Réseau de phrases). PyTorch n'est chargé qu'ici, à la demande."""
    from ecriture.phrases import EPOQUES
    f = MODELE_PHRASES.with_name("phrases_suivi.json")
    suivi = json.loads(f.read_text("utf-8")) if f.exists() else []
    maj = f.stat().st_mtime if f.exists() else time.time()
    attente = 60 * max(30, 2.5 * suivi[-1]["minutes"]) if suivi else 3600
    return {"suivi": suivi, "epoques": EPOQUES, "maj": maj, "en_cours": time.time() - maj < attente}


def ecrire_phrase(texte, personne, soin, graine):
    """Le réseau tel qu'il est à la dernière époque sauvée (relu quand le fichier change)."""
    import torch
    from ecriture.phrases import charger_modele, ecrire as ecrire_ligne
    date = MODELE_PHRASES.stat().st_mtime
    if _PHRASES["date"] != date:
        torch.set_num_threads(2)   # l'entraînement garde les autres cœurs
        modele, sauve = charger_modele(MODELE_PHRASES)
        _PHRASES.update(date=date, modele=modele, epoque=sauve["epoque"])
    modele = _PHRASES["modele"]
    style = modele.style.weight[personne % len(modele.personnes)]
    traits = ecrire_ligne(modele, texte, style, soin=soin, graine=graine)
    return {"traits": [[[round(float(x), 3), round(float(y), 3)] for x, y in t] for t in traits], "epoque": _PHRASES["epoque"]}


class Serveur(BaseHTTPRequestHandler):
    groupe, stylo, lettres, notes, parametres = 0, None, "", {"seul": {}, "controle": {}}, 0
    liaisons, lieur = 0, None
    apprentissage = {"etat": "aucun"}
    comparaison = {"etat": "aucun"}    # le réseau mesuré contre tes phrases (geste.comparer), à part  # l'écriture personnelle en cours d'apprentissage (page Ton écriture)
    verrou = threading.Lock()  # le réseau garde le suivi du dernier tracé : une demande à la fois

    def _repondre(self, code, corps, genre="application/json"):
        if not isinstance(corps, bytes):
            corps = json.dumps(corps, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", genre + "; charset=utf-8")
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def _autorise(self):
        """Refuse les demandes venues d'un autre site ouvert dans le navigateur."""
        hotes = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origine = self.headers.get("Origin")
        return self.headers.get("Host") in hotes and (origine is None or origine.removeprefix("http://") in hotes)

    def do_GET(self):
        if not self._autorise():
            return self._repondre(403, {"erreur": "interdit"})
        morceaux = urlsplit(self.path)
        chemin = morceaux.path
        if chemin in FICHIERS:
            nom, genre = FICHIERS[chemin]
            return self._repondre(200, (SITE / nom).read_bytes(), genre)
        if chemin == "/bilans":  # les essais dont le bilan est calculé, à comparer au réseau validé
            essais = sorted(BILANS_ESSAIS.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True) if BILANS_ESSAIS.exists() else []
            return self._repondre(200, [{"nom": f.stem, "groupe": int(NOM_ESSAI.fullmatch(f.stem).group(1))}
                                        for f in essais if NOM_ESSAI.fullmatch(f.stem)])
        if chemin == "/bilan":
            reseau = parse_qs(morceaux.query).get("reseau", [""])[0]
            if reseau and not NOM_ESSAI.fullmatch(reseau):  # jamais de chemin venu de la page
                return self._repondre(400, {"erreur": "nom d'essai invalide"})
            bilan = BILANS_ESSAIS / f"{reseau}.json" if reseau else DOSSIER / "bilan.json"
            if not bilan.exists():
                return self._repondre(404, {"erreur": "pas de bilan : python -m ecriture.bilan"})
            return self._repondre(200, bilan.read_bytes())
        if chemin == "/morpion/direct":
            quoi = parse_qs(morceaux.query).get("quoi", [""])[0]  # nom fixe choisi ici, jamais un chemin venu de la page
            f = Path(__file__).parent.parent / "morpion" / "modeles" / {"dessin": "direct_dessin.json", "schema": "direct_schema.json", "palier2": "direct_palier2.json", "palier3": "direct_palier3.json", "palier3_flou": "direct_palier3_flou.json",
                    "palier3_flou_sans_fleche": "direct_palier3_flou_sans_fleche.json",
                    "palier3_flou_penalite": "direct_palier3_flou_penalite.json"}.get(quoi, "direct.json")
            return self._repondre(200, f.read_bytes() if f.exists() else b'{"etat":"aucun"}')
        if chemin == "/carnet.json":
            anglais = Path(__file__).with_name("carnet.en.json")
            en = parse_qs(morceaux.query).get("langue") == ["en"] and anglais.exists()
            return self._repondre(200, (anglais if en else Path(__file__).with_name("carnet.json")).read_bytes())
        if chemin == "/mon-ecriture/etat":
            return self._repondre(200, self.apprentissage)
        if chemin == "/mon-ecriture/donnees":   # ce qui est sur le disque, pour que la page récupère ce qu'elle aurait perdu
            nom = parse_qs(morceaux.query).get("nom", [""])[0]
            fichier = DOSSIER_STYLES / f"{nom}.donnees.json"
            if not NOM_ECRITURE.fullmatch(nom) or not fichier.exists():
                return self._repondre(404, {"erreur": "rien sur le disque"})
            return self._repondre(200, fichier.read_bytes())
        if chemin == "/mon-ecriture/comparaison":
            nom = parse_qs(morceaux.query).get("nom", [""])[0]
            if not NOM_ECRITURE.fullmatch(nom):
                return self._repondre(400, {"erreur": "nom invalide"})
            if self.comparaison.get("nom") == nom and self.comparaison["etat"] in ("en cours", "erreur"):
                return self._repondre(200, self.comparaison)
            fichier = DOSSIER_STYLES / f"{nom}.mesures.json"
            if not fichier.exists():
                return self._repondre(200, {"etat": "aucun"})
            return self._repondre(200, b'{"etat": "fini", "resultat": ' + fichier.read_bytes() + b"}")
        if chemin == "/direct":
            return self._repondre(200, FICHIER_DIRECT.read_bytes() if FICHIER_DIRECT.exists() else b'{"etat":"aucun"}')
        if chemin.startswith("/liaisons/poids/"):  # les poids du réseau des liaisons, tour par tour (page Liaisons)
            tour = chemin.rpartition("/")[2]
            fichier = JOURNAL.with_name("poids") / f"tour_{tour}.bin"
            if tour.isascii() and tour.isdigit() and fichier.exists():
                return self._repondre(200, fichier.read_bytes(), "application/octet-stream")
            return self._repondre(404, {"erreur": "introuvable"})
        if chemin == "/liaisons.json":
            try:
                d = json.loads(JOURNAL.read_text("utf-8"))
                if morceaux.query == str(d["heure"]):  # la page a déjà cette version
                    d = {"heure": d["heure"]}
                return self._repondre(200, {**d, "maintenant": time.time()})
            except (OSError, ValueError, KeyError):
                return self._repondre(404, {"erreur": "aucun entraînement"})
        if chemin == "/phrases/suivi":
            return self._repondre(200, suivi_phrases())
        if chemin == "/infos":
            simples = "".join(c for c in self.lettres + "%" if c not in ACCENTS and set(decomposer(c)) <= set(self.lettres))
            accentuees = "".join(c for c in ACCENTUEES if set(decomposer(c)) <= set(self.lettres))
            return self._repondre(200, {"groupe": self.groupe, "lettres": simples + accentuees, "liaisons": self.liaisons,
                                        "mots": MOTS_LIES[self.liaisons] if self.liaisons else (MOTS[6] if self.groupe == MAJUSCULES else []) + MOTS.get(self.groupe, []),
                                        "notes": self.notes | {"humains": notes_humaines()}, "page": page_entiere(), "ecritures": ecritures(), "mesures_geste": MESURES_GESTE, "parametres": self.parametres})
        self._repondre(404, {"erreur": "introuvable"})

    def do_POST(self):
        if not self._autorise() or self.headers.get("Content-Type") != "application/json":
            return self._repondre(403, {"erreur": "interdit"})
        if self.path == "/mon-ecriture":
            return self._mon_ecriture()
        if self.path == "/mon-ecriture/sauver":
            return self._sauver_ecriture()
        if self.path == "/mon-ecriture/mesurer":
            return self._mesurer_phrase()
        if self.path == "/mon-ecriture/comparer":
            return self._comparer()
        if self.path == "/phrases/ecrire":
            return self._ecrire_phrase()
        if self.path != "/ecrire":
            return self._repondre(404, {"erreur": "introuvable"})
        try:
            taille = int(self.headers.get("Content-Length", 0))
            if not 0 <= taille <= 10_000:
                raise ValueError
            reglages = lire_demande(json.loads(self.rfile.read(taille)))
        except (ValueError, TypeError, AttributeError, OverflowError):
            return self._repondre(400, {"erreur": "demande illisible"})
        with self.verrou:
            lieur = self.lieur if reglages.pop("attache") else None
            ecriture = reglages.pop("ecriture")
            style, allure = style_de(self.stylo, ecriture), allure_de(ecriture)   # l'allure : réglée sur tes phrases (geste.py)
            page = ecrire(self.stylo, lettres=self.lettres, lieur=lieur, style=style, allure=allure, **reglages)
        self._repondre(200, page)

    def _ecrire_phrase(self):
        """Une phrase écrite par le réseau de phrases tel qu'il est maintenant (dernière époque sauvée)."""
        try:
            d = self._lire_json(2000)
            texte, personne, soin = str(d["texte"])[:60], int(d["personne"]), float(d.get("soin", 1.0))
            if not texte.strip() or not 0 <= soin <= 3:
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return self._repondre(400, {"erreur": "demande illisible"})
        with self.verrou:
            try:
                r = ecrire_phrase(texte, personne, soin, abs(int(d.get("graine", 0))))
            except FileNotFoundError:
                return self._repondre(404, {"erreur": "pas encore de réseau de phrases sauvé"})
        self._repondre(200, r)

    def _lire_json(self, limite):
        taille = int(self.headers.get("Content-Length", 0))
        if not 0 <= taille <= limite:
            raise ValueError
        return json.loads(self.rfile.read(taille))

    def _mesurer_phrase(self):
        """Les mesures du geste d'une phrase en cours d'écriture (page Ton écriture, après chaque trait)."""
        try:
            d = self._lire_json(5_000_000)
            r = mesurer_geste(_traits(d["traits"]), str(d["texte"])[:200], float(d["ligne"]), float(d["unite"]))
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, ZeroDivisionError):
            return self._repondre(400, {"erreur": "demande illisible"})
        self._repondre(200, {k: (None if v is None or v != v else round(v, 4)) for k, v in r.items()})

    def _comparer(self):
        """Lance la comparaison toi contre le réseau (quelques minutes), à part ; résultat dans styles/<nom>.mesures.json."""
        if self.comparaison.get("etat") == "en cours":
            return self._repondre(409, {"erreur": "une mesure est déjà en cours"})
        try:
            nom = str(self._lire_json(1000)["nom"])
            if not NOM_ECRITURE.fullmatch(nom) or not (DOSSIER_STYLES / f"{nom}.donnees.json").exists():
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            return self._repondre(400, {"erreur": "aucune phrase enregistrée pour ce nom"})
        etat = Serveur.comparaison = {"etat": "en cours", "nom": nom, "etape": "préparation"}

        def travail():
            try:
                res = comparer_geste(nom, suivi=lambda t: etat.update(etape=t))
                enregistrer_allure(nom, res["allure"])
                (DOSSIER_STYLES / f"{nom}.mesures.json").write_text(json.dumps(res, ensure_ascii=False), "utf-8")
                etat.update(etat="fini", etape="")
            except Exception as e:  # noqa: BLE001 — la page doit savoir que ça a raté
                etat.update(etat="erreur", etape=str(e))
        threading.Thread(target=travail, daemon=True).start()
        self._repondre(200, etat)

    def _sauver_ecriture(self):
        """Garde tout ce qui a été écrit sur la page (lettres, phrases, temps, pression) sur le disque, sans rien apprendre."""
        try:
            taille = int(self.headers.get("Content-Length", 0))
            if not 0 <= taille <= 20_000_000:
                raise ValueError
            d = json.loads(self.rfile.read(taille))
            nom = str(d["nom"])
            if not NOM_ECRITURE.fullmatch(nom):
                raise ValueError
            sauver_donnees(nom, d)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return self._repondre(400, {"erreur": "demande illisible"})
        self._repondre(200, {"ok": True})

    def _mon_ecriture(self):
        """Reçoit les lettres écrites sur la page Ton écriture, puis apprend leur empreinte, à part (quelques minutes)."""
        if self.apprentissage.get("etat") == "en cours":
            return self._repondre(409, {"erreur": "un apprentissage est déjà en cours"})
        try:
            taille = int(self.headers.get("Content-Length", 0))
            if not 0 <= taille <= 5_000_000:
                raise ValueError
            d = json.loads(self.rfile.read(taille))
            nom, guides = str(d["nom"]), {k: float(d["guides"][k]) for k in ("ligne", "x")}
            lettres = {str(c): [[[[float(x), float(y)] for x, y, *_ in t] for t in essai] for essai in essais]   # x, y ; le temps et la pression restent dans .donnees.json
                       for c, essais in d["lettres"].items() if c in self.lettres}
            if not NOM_ECRITURE.fullmatch(nom) or not lettres or guides["ligne"] <= guides["x"]:
                raise ValueError
            exemples = exemples_depuis(lettres, guides)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return self._repondre(400, {"erreur": "demande illisible"})
        etat = Serveur.apprentissage = {"etat": "en cours", "nom": nom, "etape": "préparation", "lettres": len(exemples)}

        def travail():
            try:
                empreintes = apprendre_ecriture(self.stylo, exemples, suivi=lambda t: etat.update(etape=t))
                enregistrer(nom, lettres, guides, empreintes)
                etat.update(etat="fini", etape="", reseaux=sum(e is not None for e in empreintes))
            except Exception as e:  # noqa: BLE001 — la page doit savoir que ça a raté
                etat.update(etat="erreur", etape=str(e))
        threading.Thread(target=travail, daemon=True).start()
        self._repondre(200, etat)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    dernier = dernier_groupe()
    if dernier is None:
        sys.exit("Aucun groupe n'est encore appris : python -m ecriture.groupes 1")
    Serveur.groupe, Serveur.stylo, Serveur.lettres, Serveur.notes = dernier
    Serveur.parametres = sum(v.size for s, _ in Serveur.stylo.stylos for v in s.p.values())
    Serveur.liaisons, Serveur.lieur = dernieres_liaisons()
    serveur = ThreadingHTTPServer(("127.0.0.1", PORT), Serveur)
    print(f"Page : http://127.0.0.1:{PORT}  (Ctrl+C pour arrêter)", flush=True)
    if "--sans-navigateur" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass

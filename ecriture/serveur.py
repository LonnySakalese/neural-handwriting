"""Lance la page : python -m ecriture.serveur, puis http://127.0.0.1:8766"""
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from ecriture.ecrire import Plume, ecrire
from ecriture.groupes import DOSSIER, MAJUSCULES, PERSONNE, SOIN
from ecriture.liaisons import JOURNAL, MOTS as MOTS_LIES
from ecriture.reseau import Stylo
from ecriture.signes import ACCENTS, ACCENTUEES, decomposer

PORT = 8766
PAGE = Path(__file__).with_name("page.html")
PAGE_ENTRAINEMENT = Path(__file__).with_name("entrainement.html")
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
    plume = Plume([(Stylo.charger(DOSSIER / f"groupe_{n}.npz"),
                    json.loads((DOSSIER / f"groupe_{n}.json").read_text("utf-8"))["lettres"])
                   for n in ([max(minuscules)] if minuscules else []) + [n for n in numeros if n >= MAJUSCULES]])
    return max(numeros), plume, plume.alphabet


def dernieres_liaisons():
    """(numéro, réseau) du dernier groupe de liaisons validé, ou (0, None)."""
    numeros = [int(f.stem[9:]) for f in DOSSIER.glob("liaisons_*.npz")]
    return (max(numeros), Stylo.charger(DOSSIER / f"liaisons_{max(numeros)}.npz")) if numeros else (0, None)


def lire_demande(d):
    """Vérifie une demande. Lève ValueError ou TypeError si elle est invalide."""
    soin, largeur = float(d.get("soin", SOIN)), float(d.get("largeur", 40))
    if not (0 <= soin <= 1 and 5 <= largeur <= 200):
        raise ValueError("réglage")
    suivre = d.get("suivre")
    return {"texte": str(d.get("texte", ""))[:600], "style": PERSONNE, "attache": d.get("attache") is True, "soin": soin, "largeur": largeur,
            "graine": abs(int(d.get("graine", 0))), "suivre": None if suivre is None else abs(int(suivre))}


class Serveur(BaseHTTPRequestHandler):
    groupe, stylo, lettres, liaisons, lieur = 0, None, "", 0, None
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
        if self.path == "/":
            return self._repondre(200, PAGE.read_bytes(), "text/html")
        if self.path == "/entrainement":
            return self._repondre(200, PAGE_ENTRAINEMENT.read_bytes(), "text/html")
        if self.path.startswith("/entrainement/poids/"):
            tour = self.path.rpartition("/")[2]
            fichier = JOURNAL.with_name("poids") / f"tour_{tour}.bin"
            if tour.isascii() and tour.isdigit() and fichier.exists():
                return self._repondre(200, fichier.read_bytes(), "application/octet-stream")
        if self.path.startswith("/entrainement.json"):
            try:
                d = json.loads(JOURNAL.read_text("utf-8"))
                if self.path.partition("?")[2] == str(d["heure"]):  # la page a déjà cette version
                    d = {"heure": d["heure"]}
                return self._repondre(200, {**d, "maintenant": time.time()})
            except (OSError, ValueError, KeyError):
                return self._repondre(404, {"erreur": "aucun entraînement"})
        if self.path == "/infos":
            simples = "".join(c for c in self.lettres + "%" if c not in ACCENTS and set(decomposer(c)) <= set(self.lettres))
            accentuees = "".join(c for c in ACCENTUEES if set(decomposer(c)) <= set(self.lettres))
            return self._repondre(200, {"groupe": self.groupe, "lettres": simples + accentuees, "liaisons": self.liaisons,
                                        "mots": MOTS_LIES[self.liaisons] if self.liaisons else (MOTS[6] if self.groupe == MAJUSCULES else []) + MOTS.get(self.groupe, [])})
        self._repondre(404, {"erreur": "introuvable"})

    def do_POST(self):
        if not self._autorise() or self.headers.get("Content-Type") != "application/json":
            return self._repondre(403, {"erreur": "interdit"})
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
            page = ecrire(self.stylo, lettres=self.lettres, lieur=lieur, **reglages)
        self._repondre(200, page)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    dernier = dernier_groupe()
    if dernier is None:
        sys.exit("Aucun groupe n'est encore appris : python -m ecriture.groupes 1")
    Serveur.groupe, Serveur.stylo, Serveur.lettres = dernier
    Serveur.liaisons, Serveur.lieur = dernieres_liaisons()
    serveur = ThreadingHTTPServer(("127.0.0.1", PORT), Serveur)
    print(f"Page : http://127.0.0.1:{PORT}  (Ctrl+C pour arrêter)", flush=True)
    if "--sans-navigateur" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass

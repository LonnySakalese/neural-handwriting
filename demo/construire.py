"""Prépare la démo en ligne (GitHub Pages) : la page, le code Python d'écriture et les seuls réseaux qu'elle utilise.

    python demo/construire.py _site
    python -m http.server -d _site 8000      # puis http://127.0.0.1:8000

Le navigateur fait tourner ce code Python avec Pyodide : rien n'est envoyé à un serveur.
"""
import json
import shutil
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from ecriture.groupes import DOSSIER, MAJUSCULES  # noqa: E402

# le code nécessaire pour écrire (ni l'entraînement en direct, ni le serveur, ni l'animation en GIF)
MODULES = ["__init__", "brush", "direct", "ecrire", "groupes", "indications", "lecteur", "liaisons", "majuscules",
           "plan", "reseau", "signes", "traits"]


def reseaux():
    """Les fichiers des réseaux que le labo utilise : le dernier groupe de minuscules, ceux d'après, la dernière liaison."""
    numeros = [int(f.stem[7:]) for f in DOSSIER.glob("groupe_*.npz")]
    minuscules = [n for n in numeros if n < MAJUSCULES]
    garder = ([max(minuscules)] if minuscules else []) + sorted(n for n in numeros if n >= MAJUSCULES)
    liaison = max(int(f.stem[9:]) for f in DOSSIER.glob("liaisons_*.npz"))
    return [f"groupe_{n}.{e}" for n in garder for e in ("npz", "json")] + [f"liaisons_{liaison}.npz"]


def construire(sortie):
    sortie = Path(sortie)
    if sortie.exists():
        shutil.rmtree(sortie)
    (sortie / "ecriture" / "modeles").mkdir(parents=True)
    for f in ("index.html", "ouvrier.js", "demo.py"):
        shutil.copy(RACINE / "demo" / f, sortie / f)
    shutil.copy(RACINE / "docs" / "images" / "neural-handwriting.gif", sortie / "neural-handwriting.gif")
    fichiers = ["demo.py"]
    for m in MODULES:
        shutil.copy(RACINE / "ecriture" / f"{m}.py", sortie / "ecriture" / f"{m}.py")
        fichiers.append(f"ecriture/{m}.py")
    for r in reseaux():
        shutil.copy(DOSSIER / r, sortie / "ecriture" / "modeles" / r)
        fichiers.append(f"ecriture/modeles/{r}")
    (sortie / "fichiers.json").write_text(json.dumps(fichiers), "utf-8")
    taille = sum(f.stat().st_size for f in sortie.rglob("*") if f.is_file())
    print(f"{sortie} : {len(fichiers)} fichiers pour Python, {taille / 1e6:.1f} Mo en tout")


if __name__ == "__main__":
    construire(sys.argv[1] if len(sys.argv) > 1 else "_site")

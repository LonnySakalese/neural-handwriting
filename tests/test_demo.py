"""La démo en ligne : construite à part, elle doit écrire avec ses seuls fichiers (comme dans le navigateur)."""
import json
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).parent.parent


def test_la_demo_ecrit_avec_ses_seuls_fichiers(tmp_path):
    site = tmp_path / "site"
    subprocess.run([sys.executable, str(RACINE / "demo" / "construire.py"), str(site)], check=True, capture_output=True)
    for f in json.loads((site / "fichiers.json").read_text("utf-8")) + ["index.html", "ouvrier.js", "neural-handwriting.gif"]:
        assert (site / f).is_file(), f
    code = "import json; from demo import ecrire_demo; print(ecrire_demo('Hello world! 🙂', False, True, 3, 30))"
    sortie = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, '.'); " + code],
                            cwd=site, check=True, capture_output=True, text=True).stdout
    page = json.loads(sortie)
    assert page["traits"] and page["lignes"] == 1 and page["ignores"] == ["🙂"]

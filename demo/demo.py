"""Le côté Python de la démo en ligne : charge les réseaux une fois, puis écrit les textes demandés par la page."""
import json

from ecriture.ecrire import SOIN_PAGE, Plume, ecrire
from ecriture.groupes import DOSSIER, PERSONNE
from ecriture.reseau import Stylo

_groupes = sorted(DOSSIER.glob("groupe_*.npz"), key=lambda f: int(f.stem[7:]))
_plume = Plume([(Stylo.charger(f), json.loads(f.with_suffix(".json").read_text("utf-8"))["lettres"]) for f in _groupes])
_lieur = Stylo.charger(next(DOSSIER.glob("liaisons_*.npz")))
ALPHABET = _plume.alphabet


def ecrire_demo(texte, controle=False, attache=True, graine=0, largeur=34):
    """Le texte écrit par le réseau, en JSON : {traits, lignes, ignores}."""
    page = ecrire(_plume, str(texte)[:300], style=PERSONNE, soin=SOIN_PAGE, largeur=min(max(float(largeur), 8), 60), graine=int(graine),
                  lettres=ALPHABET, controle=bool(controle), lieur=_lieur if attache else None)
    return json.dumps({k: page[k] for k in ("traits", "lignes", "ignores")})

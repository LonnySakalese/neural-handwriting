# Reprise du projet : le réseau qui écrit au stylo

État au 22 décembre 2026. Le détail technique est dans [ecriture/README.md](ecriture/README.md).

## Installer sur l'autre machine

    git clone https://github.com/LonnySakalese/neural-handwriting.git
    cd neural-handwriting
    pip install numpy pytest
    python -m pytest tests/test_ecriture.py
    python -m ecriture.serveur

Python 3.12. La page s'ouvre sur http://127.0.0.1:8766 avec les 109 caractères appris. Les données (UJI Pen Characters) se téléchargent seules au premier entraînement.

## Le projet

Un réseau de neurones en NumPy pur (LSTM, rétropropagation à la main) trace des lettres au stylo, à l'écran. Il apprend sur les gestes de 60 personnes et écrit d'une seule main.

| Groupe | Lettres | État |
|---|---|---|
| 1 | a i o x | validé, 30/30 à l'œil |
| 2 | l t e f h | validé, 30/30 |
| 3 | c g s j | validé, 30/30 |
| 4 | m n v w | validé |
| 5 | b d p r u | validé, 30/30 |
| 6 | k y z q | validé |
| 7 | les 26 majuscules, dans un réseau à part | validé |
| 8 | les chiffres, dans un réseau à part | validé |
| 9 | la ponctuation et les accents, dans un réseau à part | validé |

Lonny a validé l'ensemble à l'œil le 22 décembre 2026. Le réseau écrit le français courant.

## Les lettres attachées

Commencé le 23 décembre 2026. Six groupes, du plus simple au plus dur, décrits dans [ecriture/README.md](ecriture/README.md). Le groupe 1 (elle, celle, gel) est validé par les juges et à l'œil. Le groupe 2 (lune, une, menu) est validé par les juges et à l'œil. Pour entraîner la suite, il faut l'archive BRUSH dans `ecriture/brush/` (567 Mo, hors de git, usage non commercial seulement).

Ce qui a débloqué le groupe 1 :

1. **Entrer dans le e là où il monte.** Le e isolé commence par une barre horizontale ; dans un mot, c'est la liaison qui la remplace.
2. **Dire au réseau la place à laisser** à la lettre suivante, sinon les lettres se chevauchent.
3. **Quitter la première lettre près de la ligne**, ni trop haut dans sa queue, ni en pleine descente.
4. **Former le lecteur sur de vraies lettres attachées** : il refusait de beaux e à cause de leur trait d'entrée.

Ce qui a débloqué le groupe 2 :

1. **Viser** l'endroit où commence la lettre suivante, comme pour k et z. Sans cible, le réseau faisait des liaisons presque deux fois trop larges, et le n ressemblait à un m.
2. **Mesurer l'espace de bord à bord** chez les vraies personnes : la boucle du e déborde des deux côtés, et « menu » se lisait « manu ».
3. **Ne demander que des cibles possibles**, d'après les pentes de départ et d'arrivée.
4. **Comparer aux humains** (choix de Lonny) : les juges ne lisent que 80 % des vrais n attachés.

Le groupe 3 (verre, rêve, neuf) est validé par les juges et à l'œil. Ce qui l'a débloqué :

1. **Partir du haut.** Après r, v et w, la main redescend dans un creux avant de remonter. Le réseau vise la hauteur de ce creux.
2. **Un creux peu profond** (0,62) avant une pointe : plus bas, la remontée ajoute une jambe et le n se lit m. Ce réglage est choisi à la main.
3. **Couper à l'examen là où les vraies personnes changent de lettre.** Avant, le r gardait une longue jambe.
4. Les réglages de la cible (`plans`) se changent sans réentraîner.

Le groupe 4 (canal, madame, nuage) est validé par les juges et à l'œil. Seul le c a bloqué, car la liaison fermait son ouverture et il se lisait e. On l'aborde maintenant par le dos, puis on repasse sur son arrondi jusqu'au crochet. C'est une règle fixe dans `entrer`, pas un geste appris.

Le groupe 5 (minuit, huit, lettre) est codé, mais pas encore appris : l'entraînement a été arrêté au début, à la demande de Lonny. Pour le relancer : `python -m ecriture.liaisons 5`. Les grandes lettres sont étirées à la hauteur des nôtres, et les juges voient maintenant les points et les barres. Au tour 3, le plus dur était de partir de w, v et r.

**Après le groupe 6 : le mode « naturel »** (demandé par Lonny). Trois réglages dans la page : détaché, attaché, naturel. En mode naturel, le réseau choisit quand lever le stylo à l'intérieur d'un mot. Il l'apprend chez les personnes de BRUSH qui attachent beaucoup : 7 sur 170 lient plus de 80 % de leurs lettres, et elles écrivent d'un seul trait 72 % des mots d'au moins 5 lettres. La personne du milieu, elle, ne lie que 4 % de ses lettres. Avec si peu de personnes, vérifier qu'on n'imite pas une seule main.

Pour suivre un entraînement : http://127.0.0.1:8766/entrainement. Lonny ne peut pas juger une image de poids bruts : montrer des mesures lisibles.

## La méthode

- Un groupe à la fois. Plus de 95 % sur **chaque** lettre, trois tours de suite, puis un examen de 200 tracés par lettre.
- Ensuite, test à l'œil : 3 mots, 10 fois chacun, au moins 29 sur 30.
- Si ça bloque, chercher les mini-patterns dans les ratés. Lonny propose l'idée, elle est jugée, puis appliquée. Explications en texte.

## Ce qui a débloqué les groupes précédents

1. **Une seule façon de tracer** chaque lettre (`FACONS` dans `traits.py`) : a réglé le x.
2. **Travailler une lettre seule, puis l'assembler** avec les autres : a réglé le f et le l.
3. **La machine à états** (`plan.py`) : le réseau sait où il en est dans la lettre, et un contrôleur fait reprendre à la dernière étape correcte.
4. **La forme de chaque étape** : distingue n/u et v/r.
5. **Deux juges** : une lettre est ratée si les deux la refusent.
6. **Viser le trait précédent** (idée de Lonny) : quand le stylo se lève, le contrôleur calcule où le reposer à partir des traits réellement tracés, puis vérifie la longueur, la pente et le contact du nouveau trait. A réglé k et z, puis les majuscules à deux ou trois traits.
7. **Nettoyer les vrais gestes** : enlever la barre du q et le chapeau du J, remettre les traits de T, H, E, F et X dans un ordre unique. Donne plus d'exemples d'une même façon de faire.
8. **Un réseau par famille** : les majuscules partent des minuscules mais ne les modifient pas. Les 26 ont été apprises d'un coup. Chiffres et ponctuation dans un même réseau plafonnaient ; séparés, ils ont été validés en moins de dix minutes chacun.
9. **Composer au lieu d'apprendre** : é = e + accent, ç = c + virgule, % = rond + barre + rond. Le réseau apprend les morceaux, le programme les pose là où les vraies personnes les mettent.

## Points faibles connus

- Sans contrôleur, le réseau reste faible sur les lettres à plusieurs traits (X 42 %, H 44 %, A 60 %) et sur le a minuscule. C'est la note avec contrôleur qui valide.
- À l'œil : quelques B dont le ventre du bas ne se referme pas, quelques N et M serrés, quelques D qui dépassent en bas. Les juges les acceptent, et Lonny aussi.
- Le 8 ne se referme pas toujours en haut, un rond du % est parfois incomplet, le point du ! et du ? descend un peu sous la ligne.
- La place de l'accent grave est un choix : il n'existe pas dans le jeu de données espagnol.

## Relancer un entraînement

    python -m ecriture.groupes 9 --departs 2

lance deux entraînements à la fois, avec des hasards différents, et garde le premier validé. Compter une quinzaine de secondes par tour. Au-delà d'un fil de calcul par entraînement, ils se gênent.

    python -m ecriture.groupes 6 12 q

reprend le groupe 6 au tour 12, travaille le q seul, puis l'assemble. Les réseaux de chaque tour sont dans `ecriture/modeles/essais/`, qui n'est pas dans git.

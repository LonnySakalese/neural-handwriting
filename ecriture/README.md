# Le réseau qui écrit au stylo

Un réseau de neurones écrit à la main avec NumPy, qui apprend à écrire par petits groupes de lettres. On tape un mot, il le trace à l'écran. Tout tourne en local.

## Lancer

Double-cliquer sur `Lancer.bat` à la racine du projet, ou :

    python -m ecriture.serveur

La page s'ouvre sur http://127.0.0.1:8766. Elle utilise le dernier groupe validé par le lecteur et propose trois mots à noter 10 fois chacun.

## Les groupes

1. a i o x
2. l t e f h
3. c g s j
4. m n v w
5. b d p r u
6. k y z q
7. les 26 majuscules, dans un réseau à part qui part des minuscules sans les modifier
8. les chiffres, dans un réseau à part
9. la ponctuation et les accents, dans un réseau à part

Les lettres accentuées, le ç et le % ne sont pas appris : ils sont composés à partir de leurs morceaux (`signes.py`).

Pour chaque groupe, `python -m ecriture.groupes <numéro>` :

1. prépare deux juges : un lecteur, qui reconnaît la forme des lettres, et un juge du geste, qui compare le mouvement aux vrais exemples. Une lettre est ratée si les deux la refusent ;
2. entraîne le réseau sur les nouvelles lettres, en révisant les anciennes ;
3. fait tracer chaque lettre 100 fois sans exemple, et retravaille davantage les lettres ratées ;
4. valide si chaque lettre dépasse 95 % trois tours de suite, puis à un examen de 200 tracés.

Si une lettre bloque, `python -m ecriture.groupes 2 10 f` reprend le groupe 2 au tour 10, travaille le f seul pendant deux tours, puis l'assemble avec les autres lettres.

`python -m ecriture.groupes 5 40` reprend au tour 40 en apprentissage fin, avec toutes les lettres.

Une personne teste ensuite le groupe dans la page avant de passer au suivant.

Quand une lettre se trace de plusieurs façons, le réseau hésite entre elles. On n'en garde qu'une, dans `FACONS` (`traits.py`). Le choix est décrit lettre par lettre.

## Comment il écrit

À chaque pas, le réseau reçoit la lettre à écrire, la personne à imiter, son dernier mouvement et la position du stylo. Sa mémoire (LSTM) lui dit où il en est dans la lettre. Il prédit le mouvement suivant, et s'il faut continuer, lever le stylo ou s'arrêter.

Il trace les lettres une par une, sans les lier. Les espaces et les retours à la ligne sont calculés par `ecrire.py`.

## La machine à états

Chaque lettre a un plan (`plan.py`), tiré de ses vrais exemples : ses étapes, leur forme et la longueur du tracé. Il sert trois fois :

- **Progression.** À chaque point, le réseau sait quelle part de la lettre est tracée, et combien de traits, de sommets et de creux sont passés.
- **Pose.** Quand le stylo se lève au milieu d'une lettre, le contrôleur calcule où le reposer à partir des traits déjà tracés. Il vérifie ensuite la longueur, la pente et le contact du nouveau trait.
- **Contrôle.** Une étape mal formée, un arrêt trop tôt ou un tracé trop long renvoient à la dernière étape correcte. Si le tracé fini ressemble plus à une autre lettre faite des mêmes étapes (n et u, v et r), la lettre est refaite.

Le contrôleur n'utilise jamais les juges. L'examen note le réseau seul et avec contrôleur ; c'est la seconde note qui valide.

## Attacher les lettres

Un réseau à part (`liaisons.py`) apprend à passer d'une lettre à la suivante sans lever le stylo. Il reçoit l'endroit et la direction où la première finit, la suivante, et l'endroit où elle commence. Il trace le chemin entre les deux. L'écart entre les lettres est mesuré chez de vraies personnes, puis élargi comme l'est notre écriture. Les lettres restent celles des autres réseaux.

1. finir en bas à droite et repartir juste à côté : a c d e g l u y, vers e l f (validé)
2. remonter vers une lettre qui commence en haut à gauche : n m r u v w y p (validé)
3. partir d'une lettre qui finit en haut : après r v w f (validé)
4. revenir en arrière pour faire un rond : vers a c d g q o s (validé)
5. les grandes lettres, et les points et barres posés à la fin du mot : h b k t i j x z
6. les lettres qui finissent mal : après b j k o p q s

Ensuite viendra un mode « naturel », où il choisit lui-même quand lever le stylo. Aujourd'hui, il lie toujours deux lettres dont il connaît la liaison.

`python -m ecriture.liaisons 3` entraîne le groupe, à partir du précédent, et lui fait passer l'examen. `examen` à la fin refait seulement l'examen, `reprise` continue l'entraînement.

L'examen fait 200 tracés par paire. Une paire sous la barre est remesurée sur 2 000 tracés neufs, et c'est cette note qui décide :

- **Lecture.** Les juges doivent lire chaque lettre attachée au moins aussi bien que celles de vraies personnes, mesurées avec les mêmes juges. Cette barre est plafonnée à 95 %. Elle est plus basse pour toutes les lettres (l 92 %, n 80 %, u 49 %), car une lettre sortie de son mot est difficile à lire, même pour un humain.
- **Raccord.** 95 % des liaisons doivent arriver à l'endroit visé, dans la bonne direction. Le contrôleur en fait refaire une au plus 12 fois.

L'entraînement se suit en direct sur http://127.0.0.1:8766/entrainement : ce qu'il écrit à chaque tour, un vrai pas de correction au ralenti, ses neurones, et ce qui compte pour lui (de combien l'erreur monte quand on lui cache une information). `dedans.py` enregistre ces valeurs.

## Voir ce qui se passe

Sous le texte écrit, la page montre le réseau au travail, point par point : ce qu'il reçoit, ses 160 neurones, les zones où il hésite à aller, sa décision de lever le stylo, et les corrections du contrôleur. Ce sont ses vraies valeurs (`suivre` dans `reseau.py`).

## Fichiers

| Fichier | Rôle |
|---|---|
| `traits.py` | Lit les gestes réels et choisit la façon de tracer |
| `majuscules.py` | L'ordre des traits et la façon de tracer les majuscules |
| `signes.py` | Les chiffres, la ponctuation et la pose des accents |
| `reseau.py` | Le réseau et la rétropropagation |
| `plan.py` | Le plan de chaque lettre et le contrôle du tracé |
| `lecteur.py` | Les deux juges |
| `groupes.py` | L'entraînement par groupes, enregistré dans `modeles/` |
| `brush.py` | Lit les vrais mots attachés |
| `phrases.py` | Réseau qui écrit des phrases entières (PyTorch pour l'entraînement) ; appris sur les personnes de numéro pair de BRUSH |
| `inconnus.py` | Test sur les personnes de numéro impair (jamais vues) : style lu sur 5 phrases, réseau figé, 5 autres phrases comparées à leur marge naturelle |
| `decoupe.py` | Découpe une phrase écrite en caractères (le texte est connu) ; réglé et noté sur des personnes différentes de BRUSH |
| `liaisons.py` | Le réseau qui attache les lettres |
| `ecrire.py` | La mise en page, et le choix du réseau pour chaque caractère |
| `serveur.py`, `site/` | Le site (accueil, écrire, notes neuronales, dans le réseau, explication) et le test à l'œil |
| `humains.py` | La note de vraies personnes avec les mêmes juges, pour comparer (`python -m ecriture.humains`) |
| `page.py` | La page entière : ligne de base, taille et pente des lettres, comparées à de vraies personnes (`python -m ecriture.page`) |
| `geste.py` | Le geste d'une phrase écrite : position, temps, relevés, pente, espaces ; ta variation naturelle et le réseau comparé à elle (`python -m ecriture.geste <nom>`) |
| `style.py` | Ton écriture : apprend une empreinte de style à partir de tes lettres, sans toucher au réseau (`python -m ecriture.style --verifier` pour la mesure sur UJI) |
| `animer.py` | Un GIF du réseau qui écrit un texte (`python -m ecriture.animer "Bonjour !" bonjour.gif`) |
| `bilan.py` | Prépare la galerie des tracés du réseau seul pour la page des notes (`python -m ecriture.bilan`) |
| `indications.py` | Indications de forme (0 ovale, 8, o, p, x, s) : servent seulement à trier les tracés pendant l'auto-entraînement (`python -m ecriture.groupes 8 --auto 5`) |

Tests : `python -m pytest tests/test_ecriture.py tests/test_liaisons.py`

## Données

[UJI Pen Characters v2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2), licence CC BY 4.0, téléchargé automatiquement s'il manque : 60 personnes, deux essais par lettre. Le réseau s'entraîne sur toutes et écrit dans le style d'une seule (`PERSONNE` dans `groupes.py`).

Les liaisons sont apprises sur [BRUSH](https://github.com/brownvc/decoupled-style-descriptors) (Kotani, Tellex et Tompkin, ECCV 2020) : 170 personnes, chaque point porte sa lettre. Pour réentraîner, télécharger l'archive depuis leur page et la placer dans `ecriture/brush/brush.zip`.

**Usage non commercial seulement.** Cette condition couvre BRUSH et tout réseau entraîné avec : `modeles/liaisons_*.npz`, `modeles/decoupe.json` et `modeles/largeurs.json` sont donc partagés sous licence [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.fr).

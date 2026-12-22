# Le réseau qui écrit au stylo

Un réseau de neurones écrit à la main avec NumPy, qui apprend à écrire par petits groupes de lettres. On tape un mot, il le trace à l'écran. Tout tourne en local.

## Lancer

Double-cliquer sur `Ecrire.bat` à la racine du projet, ou :

    python -m ecriture.serveur

La page s'ouvre sur http://127.0.0.1:8766. Elle utilise le dernier groupe validé par le lecteur et propose trois mots à noter 10 fois chacun.

## Les groupes

1. a i o x
2. l t e f h
3. c g s j
4. m n v w
5. b d p r u
6. k y z q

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

Chaque lettre a un plan (`plan.py`), tiré de ses vrais exemples : ses étapes, leur forme et la longueur du tracé. Il sert deux fois :

- **Progression.** À chaque point, le réseau sait quelle part de la lettre est tracée, et combien de traits, de sommets et de creux sont passés.
- **Contrôle.** Une étape mal formée, un arrêt trop tôt ou un tracé trop long renvoient à la dernière étape correcte. Si le tracé fini ressemble plus à une autre lettre faite des mêmes étapes (n et u, v et r), la lettre est refaite.

Le contrôleur n'utilise jamais les juges. L'examen note le réseau seul et avec contrôleur ; c'est la seconde note qui valide.

## Fichiers

| Fichier | Rôle |
|---|---|
| `traits.py` | Lit les gestes réels et choisit la façon de tracer |
| `reseau.py` | Le réseau et la rétropropagation |
| `plan.py` | Le plan de chaque lettre et le contrôle du tracé |
| `lecteur.py` | Les deux juges |
| `groupes.py` | L'entraînement par groupes, enregistré dans `modeles/` |
| `ecrire.py` | La mise en page |
| `serveur.py`, `page.html` | La page et le test |

Tests : `python -m pytest tests/test_ecriture.py`

## Données

[UJI Pen Characters v2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2), licence CC BY 4.0, téléchargé automatiquement s'il manque : 60 personnes, deux essais par lettre. Le réseau s'entraîne sur toutes et écrit dans le style d'une seule (`PERSONNE` dans `groupes.py`).

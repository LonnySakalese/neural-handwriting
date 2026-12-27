# neural-handwriting

[English](README.md) | **Français**

![Le réseau écrit « neural-handwriting » au stylo](docs/images/neural-handwriting.gif)

**[L'essayer dans le navigateur →](https://lonnysakalese.github.io/neural-handwriting/)** On tape un texte et le réseau l'écrit, sans rien installer.
L'histoire, échecs compris : [un réseau d'écriture manuscrite en NumPy pur, noté contre 60 vraies personnes](docs/article.fr.md).

**Des réseaux de neurones qui s'expriment par des traits : ils écrivent au stylo, et dessinent leur raisonnement.**

Tout est construit à la main et tourne en local sur un simple processeur. Pas de modèle géant téléchargé : chaque réseau est écrit,
entraîné et testé ici, souvent en NumPy avec la rétropropagation écrite à la main.

![Tableau de bord du labo](docs/images/tableau-de-bord.png)

## Les projets

| Projet | En une phrase | Où en est-il |
|---|---|---|
| [Écriture au stylo](ecriture/) | Un LSTM en NumPy pur trace chaque lettre au stylo, un mouvement après l'autre. | 80 caractères, **au niveau humain pour 69** (lisibilité, sans aucune aide) |
| [Lettres attachées](ecriture/README.md#attacher-les-lettres) | Un second réseau relie les lettres d'un mot sans lever le stylo. | groupes 1 à 4 validés sur 6 |
| [Pensée dessinée](morpion/) | Une IA de morpion à 5 doit décider en ne regardant que son propre dessin : ce dessin dit-il vraiment ce qui décide son coup ? | recherche en cours, 6 expériences |

Le site du labo s'ouvre en anglais ; le bouton **FR | EN** en bas du menu le passe en français.

## Écriture au stylo

Le réseau apprend sur les gestes de 60 personnes (UJI Pen Characters), puis écrit dans le style d'une seule.
Quatre réseaux (minuscules, majuscules, chiffres, ponctuation) : LSTM de 160 neurones, mélange de 10 gaussiennes,
environ 158 000 paramètres chacun. Un contrôleur peut l'aider à reposer le stylo, mais **la note officielle est toujours celle du réseau seul**,
mesurée sur des tracés neufs.

Mais un juge peut se tromper. Avant de croire sa note, on l'a donc testé sur de vraies écritures humaines, de personnes
qu'il n'a jamais vues (`python -m ecriture.humains`) : il n'en lit que **93,5 %**, et confond surtout W/w, O/o, Z/z.
Les vraies personnes deviennent alors la référence : un caractère est **au niveau humain** si le réseau est lu au moins aussi bien qu'elles.

| | Au niveau humain | Réseau seul | Vraies personnes, mêmes juges |
|---|---|---|---|
| Minuscules | 26 / 26 | 99,6 % | 94,0 % |
| Majuscules | 21 / 26 | 97,5 % | 88,8 % |
| Chiffres | 9 / 10 | 98,6 % | 96,9 % |
| Ponctuation | 13 / 18 | 97,6 % | 97,6 % |
| **Total** | **69 / 80** | **98,3 %** | **93,5 %** |

Les 11 caractères sous le niveau humain sont à 99,4 % de ce niveau en moyenne ; les plus loin sont `'`, `?`, `Q` et `D`,
les prochaines cibles. Cette note mesure la **lisibilité** (comprend-on quelle lettre c'est ?), pas la ressemblance avec une main
humaine : le réseau écrit toujours dans le même style, régulier, alors que chaque personne écrit à sa façon.

Les juges lisent un caractère à la fois. Une seconde mesure regarde donc la **page entière** (`python -m ecriture.page`) :
la régularité des lettres entre elles, comparée aux mêmes 60 personnes (plus c'est bas, plus c'est régulier).

| Écart | 60 personnes (médiane) | Personne imitée | Réseau seul |
|---|---|---|---|
| Ligne de base (hauteur de x) | 0,16 | 0,15 | 0,16 |
| Taille des petites lettres | 17 % | 14 % | 13 % |
| Pente (chaque lettre comparée à elle-même) | 2,4° | 2,4° | 2,2° |

Les trois sont au niveau humain. Une première version mélangeait la pente de toutes les lettres à hampe et trouvait à tort
le réseau irrégulier ; mais un b et un l ne penchent pas pareil par nature : chaque lettre est donc comparée à elle-même. Dans les phrases, une petite mise en page pose
chaque caractère sur la ligne (un décalage seulement ; les formes sont celles du réseau), et les pages sont écrites au soin 0,9,
que les juges lisent aussi mieux : 99,1 % contre 98,3 % à 0,8, le réglage des notes officielles (fiches D4 et E10).

![Le réseau écrit une phrase](docs/images/ecrire.png)

**Ta propre écriture.** Sur la page *Ton écriture*, tu écris chaque caractère deux fois ; le réseau écrit ensuite dans un
style proche du tien, en 1 à 2 minutes. Le réseau lui-même ne change pas : on apprend seulement une empreinte de style de
24 nombres par réseau (`ecriture/style.py`), et tes lettres restent sur ton ordinateur. Testée sur 10 personnes de UJI
(apprise sur leur premier essai, vérifiée sur le second, jamais vu), l'empreinte explique mieux leur écriture que le style
moyen dans 37 cas sur 40. Limite honnête : elle reste lisible au niveau des vraies personnes pour les lettres (95,8 % en
minuscules, 87,7 % en majuscules), mais en dessous pour les chiffres et la ponctuation (93,0 % et 91,4 %, contre 99 % pour
le style imité), et elle ne peut que mélanger les 60 styles connus, pas en inventer un très différent (fiche E11).

Ce qui a le plus servi : apprendre par petits groupes de lettres, une machine à états qui dit au réseau où il en est dans la lettre,
deux juges indépendants (forme et geste), et viser le trait précédent quand le stylo se repose. Le détail est dans
[ecriture/README.md](ecriture/README.md) et le journal de bord dans [docs/journal-ecriture.md](docs/journal-ecriture.md).

## Pensée dessinée

Une IA de jeu coupée en deux : une partie regarde la grille et dessine, l'autre ne voit **que le dessin** et choisit la case.
Tout ce qui décide le coup passe donc par le dessin, et on peut le tester : effacer une marque, la déplacer, montrer une toile vide.

![Le réseau dessine le schéma de la partie](docs/images/pensee-dessinee.png)

| Expérience | Ce que voit le décideur | Même coup que le moteur | Ce qu'on en retient |
|---|---|---|---|
| Témoin | la grille | 46,8 % | bat son professeur (profondeur 2) 12 fois sur 20 sans rien calculer |
| Dessiner ce qu'il voit | — | — | 96,4 % des schémas parfaits |
| Jouer sur son schéma | les lignes, sans les pions | 37,3 % | il voit le 4 mais pas la case vide qui le finit |
| Marques libres | lignes + 3 marques | 39,0 % | il montre des pions ; marques surtout décoratives |
| Floues puis nettes | idem | 37,1 % | invente la flèche « je joue ici » ; le flou cache de l'information |
| Flèche interdite | idem | 30,9 % | la règle a fuité la réponse : il lit le trou laissé par la gomme |

Les échecs sont gardés : chacun a montré un piège que les mesures ont attrapé. Méthode, mesures et revue de littérature :
[morpion/README.md](morpion/README.md) et [reports/](reports/).

![Jouer contre le moteur, qui griffonne sa réflexion](docs/images/morpion.png)

## Lancer

Python 3.11 ou plus, sous Windows, macOS ou Linux.

    pip install -r requirements.txt
    python -m ecriture.serveur

Le labo s'ouvre sur http://127.0.0.1:8766 (sous Windows : double-cliquer sur `Lancer.bat`).
Les données d'écriture se téléchargent seules au premier entraînement.

    python -m ecriture.animer "Bonjour !" bonjour.gif     # un GIF du réseau qui écrit ton texte

Le GIF du haut est fait ainsi (réseau seul, lettres attachées, `--graine 1`). La démo en ligne (`demo/`) fait tourner le même code Python dans le navigateur, avec Pyodide.

    python -m pytest            # tous les tests

Chaque projet explique ses propres commandes dans son README.

## La méthode

- **Une seule chose change à la fois**, et chaque essai a son **témoin** : le même entraînement, sans le changement testé.
- **La note se mesure sur des exemples neufs**, jamais sur ceux qui ont servi à choisir un réglage.
- **Diagnostiquer avant de corriger** : regarder les ratés, puis mesurer ce que fait le réseau au moment de l'erreur.
- **Chaque essai a sa fiche** dans le carnet d'expériences (page *Carnet* du labo, fichier `ecriture/carnet.json`) : question, méthode, témoin, chiffres et conclusion, échecs compris.

## Dossiers

    ecriture/        réseau qui écrit au stylo, lettres attachées, et le site du labo (ecriture/site/)
    morpion/         pensée dessinée : moteur, témoin, paliers de dessin, mesures
    reports/         revue de littérature sur la pensée dessinée et la fidélité des IA
    research_notes/  notes de cette revue, source par source
    demo/            démo en ligne : le même code Python, lancé dans le navigateur (publiée sur GitHub Pages)
    docs/            journal de bord et images du README
    tests/           tests

## Licence

Le code est sous [licence MIT](LICENSE). Exception : les réseaux de liaisons (`ecriture/modeles/liaisons_*.npz`)
et les réglages du découpage des phrases (`decoupe.json`, `largeurs.json`) sont appris sur BRUSH, réservé à un usage non commercial, et sont donc sous CC BY-NC 4.0.
Les jeux de données gardent leur propre licence ; ils sont téléchargés, pas redistribués ici.

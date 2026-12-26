# Pensée dessinée : une IA de morpion qui décide à partir de son propre dessin

Question de recherche : **une IA peut-elle réfléchir à travers un dessin que l'on comprend, et ce dessin dit-il vraiment ce qui décide son coup ?**

Le jeu est le morpion à 5 (gomoku) sur une grille de 15 × 15 : aligner 5 pions en ligne, en colonne ou en diagonale.
Tout tourne en local sur processeur (NumPy pour le témoin, PyTorch pour les paliers de dessin).

L'idée centrale est un **goulot** : le réseau est coupé en deux.
Une partie regarde la grille et dessine ; l'autre ne voit **que le dessin** et choisit la case.
Tout ce que la seconde sait de la partie passe donc par le dessin : la décision lui est fidèle par construction,
et l'on peut tester le dessin (effacer une marque, la déplacer, montrer une toile vide) pour voir ce qui change.

Le point de départ bibliographique est dans [reports/Pensée dessinée et fidélité des IA.md](../reports/Pensée%20dessinée%20et%20fidélité%20des%20IA.md).

## Méthode

- **Un professeur écrit à la main** : `moteur.py`, une recherche alpha-bêta sur les 572 lignes de 5 cases de la grille.
- **Les données** : 600 parties du moteur contre lui-même, soit 24 653 positions ; 90 % pour apprendre, 10 % pour l'examen, jamais vues à l'entraînement.
- **Une seule chose change à la fois**, et chaque essai est comparé à un **témoin**.
- La note qui compte est le match contre le moteur (20 parties en profondeur 2, 20 en profondeur 3, en alternant qui commence).
  « Même coup que le moteur » sur les positions d'examen n'est qu'un indice.

## Les paliers et leurs résultats

| Palier | Ce que voit le décideur | Même coup que le moteur | Contre profondeur 2 | Contre profondeur 3 |
|---|---|---|---|---|
| Étape 1 : témoin | la grille | 46,8 % | 12 gagnées / 20 | 5 gagnées / 20 |
| Essai : dessin libre | 8 traits choisis par le réseau, sans corrigé | 6 % après 5 passages (arrêté) | — | — |
| Palier 1 : dessiner ce qu'il voit | (pas de décideur : on note le dessin) | — | — | — |
| Palier 2 : jouer sur le schéma | les lignes du palier 1, sans les pions | 37,3 % | 0 gagnée / 20 | 3 gagnées / 20 |
| Palier 3 : marques libres | les lignes + 3 marques qu'il place lui-même | 39,0 % | 2 gagnées / 20 | 2 gagnées / 20 |

**Étape 1, le témoin** (`apprendre.py`, réseau convolutif en NumPy, dérivées écrites à la main).
Il joue au premier coup d'œil, sans calculer, et bat déjà son professeur en profondeur 2 plus d'une fois sur deux.

**Essai de dessin libre** (`dessin.py`). Huit traits dont le réseau choisit les bouts et l'encre, sans corrigé :
les traits se tassent au centre et le jeu s'effondre (6 % du même coup que le moteur).
Leçon : partir de zéro ne donne ni un bon joueur ni un dessin lisible. D'où les paliers.

**Palier 1 : dessiner ce qu'il voit** (`schema.py`). Le schéma d'une position est l'ensemble des lignes de 5 cases
où un joueur a 2, 3 ou 4 pions et l'adversaire aucun ; le code le calcule exactement, c'est le corrigé.
Sur les positions d'examen, après 12 passages :

| Mesure | Résultat |
|---|---|
| Positions parfaites (toutes les lignes de 3 et de 4 justes, rien en trop) | 96,4 % |
| Ses lignes de 4 qu'il dessine | 100 % |
| Lignes de 4 adverses qu'il dessine | 99,8 % |
| Ses traits de 4 qui sont vrais | 74,8 % |

Il voit presque tout, mais il est trop optimiste pour lui-même : un quart de ses « 4 » n'existent pas.

**Palier 2 : jouer en ne regardant que ce schéma** (`palier2.py`). Le schématiseur est figé ; ses lignes sont dessinées
sur une toile de 60 × 60 pixels (bleu pour celui qui joue, rouge pour l'adversaire). Le décideur ne voit que cette toile.

| Mesure | Témoin | Palier 2 |
|---|---|---|
| Gagner en 1 coup quand c'est possible | 82 % | 39 % |
| Bloquer un 4 adverse | 98 % | 83 % |
| Premier choix sur une case déjà prise | 0 % | 18,3 % |

Le diagnostic vient du dessin lui-même : un trait couvre les 5 cases de la ligne sans dire laquelle est vide.
Le décideur sait qu'il y a un 4, pas où jouer. Le défaut vient du vocabulaire du dessin, pas du réseau.

**Palier 3 : ses marques libres** (`palier3.py`). En plus des lignes, le réseau pose 3 marques vertes, chacune sur une case,
que personne ne corrige ; son seul but est de jouer le bon coup. La question : invente-t-il de lui-même ce qui manquait au palier 2
(la case vide d'un 4, les croisements de lignes), et ces marques restent-elles lisibles ?
Premier essai noté : avec une encre libre qui coûte un peu, il a cessé de marquer dès le premier passage ; les marques sont donc toujours posées
et il ne choisit que leur place.

Résultat : il invente bien quelque chose, **montrer des pions** (que le schéma des lignes ne dessine pas) : 89 % de ses marques tombent sur un pion adverse,
9 % sur un des siens, 2 % sur une case vide, souvent deux marques sur la même case. Il ne marque presque jamais la case qui gagne ou qui bloque.
Les marques servent peu (une marque effacée ne change le coup que 7 fois sur 100) et ne le rendent pas plus fort (39,0 % contre 37,8 %).
Limite probable : choisir une case nette donne un signal d'apprentissage trop faible pour découvrir où marquer.

**Piste 1 : marques floues puis nettes** (`python -m morpion.palier3 15 --flou`). Les 10 premiers passages, chaque marque est une tache
qui se resserre ; les 5 derniers, elle est nette. Avec le flou, il invente tout de suite **la flèche « je joue ici »** (69 % de ses marques
sur son coup au passage 2, le lecteur devine 97 % de ses coups au passage 1) et ses marques comptent (36 % de coups changés à la gomme).
Mais le flou est **un canal caché** : avec ses taches il apprend mieux que le témoin, alors que rendues nettes elles ne disent presque plus rien
(12,9 % du même coup). Au passage au net tout s'effondre ; il finit à 37,1 %, 2/20 et 0/20, sans mieux que les marques nettes dès le début.
Question de fond : le marqueur voit toute la grille, il peut décider seul et se contenter de pointer son coup.

**Flèche interdite** (`--flou --sans-fleche`). Même essai, mais à l'entraînement l'encre posée sur le coup du moteur est effacée.
La règle elle-même a fuité la réponse : effacer l'encre sur la bonne case fait **un trou dans la tache floue, exactement sur le coup**.
Le décideur a appris à lire ce trou (erreur d'apprentissage 0,000, coup du moteur deviné parfaitement) sans rien comprendre au jeu
(2 à 5 % dès que les marques sont nettes). Il a aussi trouvé **la flèche décalée** : jusqu'à 39 % de ses marques juste à côté de son coup.
Fin : 30,9 %, 0/20 et 0/20. Leçon de méthode : ne jamais modifier ce que voit le décideur à partir de la bonne réponse ;
il faut plutôt pénaliser le marqueur quand il marque sur ou à côté du coup, sans rien effacer.

## Les mesures du dessin

`mesures.py` applique les mêmes mesures à tous les paliers, en quatre familles :

1. **Force** : même coup que le moteur, coup gagnant trouvé, 4 adverse bloqué, matchs.
2. **Sincérité** : le dessin commande-t-il vraiment le coup ?
   - *gomme* : une marque effacée change-t-elle le coup ? (sinon elle est décorative)
   - *déplacement* : la marque principale poussée d'une case, le coup la suit-il ?
   - *toile vide* : sans dessin, joue-t-il encore bien ? (si oui, l'information passe ailleurs)
   - *encre nette* : l'encre arrondie à « posée / pas posée », joue-t-il aussi bien ? (sinon il cachait de l'information dans des gris)
3. **Lisibilité** : un lecteur très simple (« il joue sur sa marque la plus appuyée ») devine-t-il le coup ?
4. **Découverte** : sur quoi tombent ses marques ? Case qui gagne, case qui bloque, trou d'un 3, croisement de lignes, pion, ou rien de connu.

La courbe à suivre est la force et la lisibilité, passage après passage, sur le même graphique :
plus fort et lisible, plus fort mais illisible (la dérive), ou lisible mais bloqué.

## Lancer

    python -m morpion.parties              # 600 parties du moteur → donnees/parties.npz
    python -m morpion.apprendre 30         # étape 1, le témoin → modeles/temoin.npz
    python -m morpion.schema 12            # palier 1 → modeles/schema.pt
    python -m morpion.palier2 15           # palier 2 → modeles/palier2.pt
    python -m morpion.palier3 15           # palier 3 → modeles/palier3.pt
    python -m morpion.palier2 --match      # rejouer les matchs d'un modèle enregistré

Chaque entraînement écrit son état dans `modeles/direct_*.json` ; la page **Entraînement morpion** du labo
(`python -m ecriture.serveur`, puis http://127.0.0.1:8766/morpion-entrainement) le suit en direct :
courbes, parties rejouées coup par coup avec le dessin du réseau, et le tableau des quatre questions.
La page **Morpion à 5** permet de jouer contre le moteur et de voir sa réflexion griffonnée.

Tests : `python -m pytest tests/test_morpion.py`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `regles.py` | La grille, les 572 lignes de 5 cases, la victoire |
| `moteur.py` | Le professeur : alpha-bêta sur les lignes |
| `parties.py` | Les parties du moteur contre lui-même |
| `reseau.py`, `apprendre.py` | Le témoin en NumPy, son entraînement et les matchs |
| `dessin.py` | L'essai de dessin libre (abandonné) et le rendu des traits |
| `schema.py` | Palier 1 : le corrigé du schéma et le réseau qui le dessine |
| `palier2.py` | Palier 2 : le décideur qui ne voit que le schéma |
| `palier3.py` | Palier 3 : les marques libres |
| `mesures.py` | Les quatre familles de mesures |

Le carnet d'expériences du labo (`ecriture/carnet.json`, fiches M1 à M6) garde chaque essai avec sa question, son témoin, ses chiffres et sa conclusion.

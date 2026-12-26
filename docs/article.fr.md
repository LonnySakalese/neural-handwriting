# Un réseau d'écriture manuscrite en NumPy pur, noté contre 60 vraies personnes

[English](article.md)

![Le réseau écrit « neural-handwriting »](images/neural-handwriting.gif)

**[L'essayer dans le navigateur](https://lonnysakalese.github.io/neural-handwriting/)** · [Code et carnet d'expériences](https://github.com/LonnySakalese/neural-handwriting)

Je voulais comprendre de l'intérieur comment une machine écrit à la main, alors je l'ai construite de zéro : un petit réseau
récurrent qui écrit au stylo, un point à la fois, dans le style d'une personne. Pas de PyTorch pour cette partie, pas de
modèle pré-entraîné : NumPy, la rétropropagation écrite à la main, et un simple processeur.

Cet article parle surtout de mesure. Faire dessiner des lettres au réseau était la partie facile. Savoir s'il écrit *bien*,
sans me raconter d'histoires, a pris l'essentiel du travail.

## Le montage

Les données sont [UJI Pen Characters](https://archive.ics.uci.edu/dataset/217/uji+pen+characters) : 60 personnes qui écrivent
lettres, chiffres et signes au stylet, deux fois chacune, avec le trajet complet du stylo. Tout le monde est mis à la même
échelle et posé sur la même ligne, puis chaque geste est découpé en petits pas réguliers.

Le modèle suit Graves (2013) : un LSTM (160 neurones) qui donne un mélange de 10 gaussiennes pour le prochain mouvement du
stylo, plus la probabilité de lever le stylo ou de s'arrêter. Il y en a quatre (minuscules, majuscules, chiffres, ponctuation),
d'environ 158 000 paramètres chacun. À chaque pas, le réseau reçoit aussi où il en est dans la lettre : encre déjà tracée,
traits commencés, sommets et creux passés. Il écrit dans le style d'une personne du jeu de données.

Il y a aussi un **contrôleur** : du code écrit à la main qui repose le stylo au bon endroit et fait recommencer les ratés
évidents. Il rend le résultat plus joli, et c'est justement pour ça que **la note officielle ne l'utilise jamais**. Tous les
chiffres ci-dessous sont ceux du réseau seul.

## Qui décide de ce qui est lisible

Deux juges indépendants lisent chaque tracé : un classifieur de formes (le *lecteur*) et un juge des plus proches voisins sur
le geste lui-même. Un tracé n'est raté que si les deux le refusent. Les notes sont toujours mesurées sur des tracés neufs,
jamais sur ceux qui ont servi à choisir un tour d'entraînement, et chaque essai a un témoin : le même entraînement sans le
changement testé.

## Les ratés ne venaient pas des formes

Mon premier diagnostic était faux, et c'est instructif. Les traits eux-mêmes étaient bons. Le réseau ratait
l'*organisation* : quand lever le stylo, où le reposer, quand s'arrêter. Un H dont la barre flotte dehors, un X qui ne se
croise jamais.

J'ai donc compté ces instants clés cinq fois plus dans l'erreur. Face à un témoin entraîné aussi longtemps, ça a fait gagner
3 à 10 points selon le réseau (les majuscules passent de 86,8 % à 97,5 %, le H de 36 % à 96 %). Les compter dix fois plus
n'a rien apporté de plus : ce qui restait n'était plus une question d'instants clés.

## L'auto-entraînement, et sa dérive

Pour transmettre un style (un `o` fermé, un vrai `8`), je laisse le réseau écrire, je garde les tracés acceptés par les juges
et qui respectent une indication de forme simple, et il s'entraîne dessus. Le `o` fermé passe de 93 à 270 tracés conformes
sur 300.

La première version a dérivé. À chaque sélection, les juges tolèrent un peu plus, le réseau s'entraîne dessus et l'amplifie :
le `7` est devenu trois fois plus large que les vrais. C'est le piège classique de l'auto-entraînement, de la même famille
que le « reward hacking ». Un garde-fou sur la forme l'a réglé.

## Le 8

Le `8` était le caractère le plus dur : 53 % au départ. Mon intuition était qu'il boucle tout de suite au lieu de se croiser
au milieu, et les mesures l'ont confirmé : les 8 ratés ne reviennent pas au centre après le premier demi-arc ; ils longent le
bord gauche et deviennent un 6 ou un 0.

Deux choses n'ont pas marché, et le carnet les garde. Mélanger le style de 11 personnes a brouillé le moment le plus délicat.
Compter les virages plus fort dans l'erreur a *triplé* l'erreur visée : quand la courbe change de sens, la décision est déjà
prise. L'auto-entraînement avec garde-fou a amené le 8 à 94 %. La vraie limite est dans la structure : le réseau ne sait pas
où il a commencé, donc il ne peut pas savoir où se croiser.

## 98,3 %, c'est bien ?

Le réseau seul est lu 98,3 % du temps, en moyenne sur 80 caractères. Ce chiffre ne veut rien dire sans référence, alors j'ai
donné aux mêmes juges les vraies écritures des 60 personnes, chacune notée par des juges qui ne l'avaient jamais vue.

Ils ne lisent que **93,5 %** des vraies personnes. Ce sont les juges qui se trompent : ils confondent W/w, O/o, Z/z. Les
vraies personnes sont donc devenues la référence : un caractère est **au niveau humain** si le réseau est lu au moins aussi
bien qu'elles.

| | Au niveau humain | Réseau seul | Vraies personnes, mêmes juges |
|---|---|---|---|
| Minuscules | 26 / 26 | 99,6 % | 94,0 % |
| Majuscules | 21 / 26 | 97,5 % | 88,8 % |
| Chiffres | 9 / 10 | 98,6 % | 96,9 % |
| Ponctuation | 13 / 18 | 97,6 % | 97,6 % |
| **Total** | **69 / 80** | **98,3 %** | **93,5 %** |

Je fais attention à ne pas dire « plus lisible que les humains ». Le réseau écrit toujours dans le même style régulier, celui
sur lequel le juge du geste est construit, et les juges ont vu les vraies lettres de la personne qu'il imite. On mesure la
lisibilité, pas l'air humain.

## Ce que les juges ne voient pas

Une fois le réseau dans une démo, la première chose que j'ai tapée est `Hello world!`, et le point du `!` est tombé sous la
ligne. Pourtant le `!` avait 99,5 %.

Les juges lisent chaque caractère seul, jamais sa place sur la ligne. Et le réseau copiait fidèlement une habitude de la
personne qu'il imite : elle descend la barre du `!` jusqu'à la ligne et pose le point dessous (point le plus bas à −0,40
hauteur de x, contre −0,18 pour les 60 personnes). Les majuscules et les chiffres flottaient aussi au-dessus de la ligne.

La correction relève de la mise en page, pas du dessin : chaque caractère est posé sur la ligne d'un seul bloc, et `!` `?`
sont ramenés à la hauteur d'une majuscule. Les formes restent celles du réseau. J'ai aussi baissé la température de tirage,
comme le fait Graves, et je l'ai vérifiée avec les juges avant de l'adopter : 99,1 % au lieu de 98,3 %. La note officielle
reste à l'ancien réglage, pour rester comparable avec tout ce qui précède.

Ensuite, j'ai mesuré la page entière face aux mêmes 60 personnes : la régularité de la ligne de base, de la taille des petites
lettres et de la pente. Ma première version disait que la pente était le point faible du réseau. C'était ma mesure qui se
trompait : elle mélangeait toutes les grandes lettres, et un `b` ne penche pas comme un `l`. Comparé lettre par lettre, à
nombre d'exemples égal, le réseau est au niveau humain sur les trois au réglage des pages (au réglage officiel, la ligne de
base est un peu moins régulière que la personne médiane).

## Le vrai code dans un navigateur

La démo ne réécrit rien en JavaScript. Le navigateur télécharge Python et NumPy grâce à [Pyodide](https://pyodide.org), les
mêmes fichiers Python que le dépôt, et 2 Mo de poids. Environ 12 Mo la première fois ; ensuite une phrase prend une à deux
secondes, et rien ne quitte ta machine.

## Ce que j'en retiens

- **Mesurer la mesure.** Deux fois, le problème venait du juge ou de ma mesure, pas du réseau.
- **Garder les échecs.** Le poids qui a triplé une erreur m'a plus appris que la plupart des réussites.
- **Séparer le modèle de l'aide.** Un contrôleur écrit à la main rend une démo superbe et une note sans valeur.

Le [carnet d'expériences](https://github.com/LonnySakalese/neural-handwriting) a une fiche par essai : question, méthode,
témoin, chiffres et conclusion, échecs compris. Le dépôt contient aussi un second projet, plus ouvert : une IA de morpion à 5
qui doit décider en ne regardant que son propre dessin, pour tester si un « raisonnement » dessiné montre vraiment ce qui
décide le coup.

Les retours sont les bienvenus, surtout sur l'évaluation : comment jugeriez-vous une page entière d'écriture ?

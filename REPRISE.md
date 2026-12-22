# Reprise du projet : le réseau qui écrit au stylo

État au 22 décembre 2026. Le détail technique est dans [ecriture/README.md](ecriture/README.md).

## Installer sur l'autre machine

    git clone https://github.com/LonnySakalese/Zero-prototype.git
    cd Zero-prototype
    pip install numpy pytest
    python -m pytest tests/test_ecriture.py
    python -m ecriture.serveur

Python 3.12. La page s'ouvre sur http://127.0.0.1:8766 avec le groupe 5. Les données (UJI Pen Characters) se téléchargent seules au premier entraînement.

## Le projet

Un réseau de neurones en NumPy pur (LSTM, rétropropagation à la main) trace des lettres au stylo, à l'écran. Il apprend sur les gestes de 60 personnes et écrit d'une seule main.

| Groupe | Lettres | État |
|---|---|---|
| 1 | a i o x | validé, 30/30 à l'œil |
| 2 | l t e f h | validé, 30/30 |
| 3 | c g s j | validé, 30/30 |
| 4 | m n v w | validé |
| 5 | b d p r u | validé, 30/30 |
| 6 | k y z q | **en cours, bloqué sur k et z** |

Ensuite, pas commencés : majuscules, accents, chiffres, ponctuation.

## La méthode

- Un groupe à la fois. Plus de 95 % sur **chaque** lettre, trois tours de suite, puis un examen de 200 tracés par lettre.
- Ensuite, test à l'œil : 3 mots, 10 fois chacun, au moins 29 sur 30. Pour le groupe 6 : kayak, quiz, quinze.
- Si ça bloque, chercher les mini-patterns dans les ratés. Lonny propose l'idée, elle est jugée, puis appliquée. Explications en texte.

## Ce qui a débloqué les groupes précédents

1. **Une seule façon de tracer** chaque lettre (`FACONS` dans `traits.py`) : a réglé le x.
2. **Travailler une lettre seule, puis l'assembler** avec les autres : a réglé le f et le l.
3. **La machine à états** (`plan.py`) : le réseau sait où il en est dans la lettre, et un contrôleur fait reprendre à la dernière étape correcte.
4. **La forme de chaque étape** : distingue n/u et v/r.
5. **Deux juges** : une lettre est ratée si les deux la refusent.

## Le problème actuel : k et z

y et q sont proches de 100 %. k et z oscillent autour de 95 % depuis le tour 11. Au tour 19, les 26 lettres ont passé la barre, mais jamais trois tours de suite.

**Mini-pattern : le deuxième trait est posé trop haut.** Mesuré sur 300 k et 300 z avec contrôleur (tours 16, 18 et 20). Hauteurs : 0 = la ligne, 1 = le haut d'un « x ».

| Départ du 2e trait | Vraies lettres | Réussies | Ratées |
|---|---|---|---|
| z (petite barre) | 0,45 | 0,53 | 0,65 |
| k (jambe) | 0,66 | 0,80 | 1,26 |

- **z** : 26 ratés sur 300, dont 24 lus « t ». La barre est aussi trop longue (1,01 au lieu de 0,69) et monte.
- **k** : 11 ratés sur 300, dont 7 lus « n ». Sans contrôleur, il oublie la jambe dans 17 ratés sur 30, mais le contrôleur le rattrape.

**Pourquoi le contrôleur laisse passer :** il juge chaque étape séparément, avec une marge large, et ne vérifie pas comment les deux traits s'accrochent. La petite barre traverse le z dans 100 % des exemples appris, mais dans 65 % des z acceptés.

**Autres faiblesses :**
- Le k n'a que 31 exemples, et le q 35.
- Le juge du geste ne reconnaît que 42 % des vrais k et 63 % des vrais q : il aide peu sur ces lettres.
- Sans contrôleur, le réseau est à environ 95,5 % de moyenne, contre environ 99 % au groupe 5.

**Question ouverte, à Lonny de proposer :** qu'ajouter à la machine à états pour que le stylo se repose au bon endroit dans les lettres en deux traits ?

## Reprendre l'entraînement

Le réseau du tour 19 est inclus. Pour continuer en apprentissage fin :

    python -m ecriture.groupes 6 19

Pour travailler k et z seuls, puis assembler :

    python -m ecriture.groupes 6 19 kz

Pour repartir du groupe 5 validé :

    python -m ecriture.groupes 6

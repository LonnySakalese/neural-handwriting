/* Langue du labo : français ou anglais.

Les pages sont écrites en français. En anglais, ce fichier traduit chaque texte affiché, y compris ceux que les pages
ajoutent en direct (un MutationObserver relit tout ce qui change). Les nombres sont remplacés par # pour chercher la
traduction, puis remis à leur place au format anglais (98,3 % devient 98.3%). Un texte sans traduction reste en français.

Choix gardé dans ce navigateur (localStorage « labo-langue ») ; par défaut, l'anglais.
*/
const LANGUE = (() => {
  try { const l = localStorage.getItem('labo-langue'); if (l === 'fr' || l === 'en') return l; } catch { /* stockage fermé */ }
  return 'en';
})();
const changerLangue = l => { try { localStorage.setItem('labo-langue', l); } catch { /* stockage fermé */ } location.reload(); };
document.documentElement.lang = LANGUE;

/* Les textes, nombres remplacés par #. */
const EN = {
  // ---------- Réseau de phrases
  'Réseau de phrases': 'Sentence network', 'Réseau de phrases · neural-handwriting': 'Sentence network · neural-handwriting',
  "Un seul réseau écrit la ligne entière : les liaisons, les espaces et la pente viennent de lui, pas de règles. Il apprend sur les phrases de # personnes de BRUSH (numéro pair) ; les # autres ne lui sont jamais montrées, elles servent au test.":
    'One network writes the whole line: the joins, the spaces and the slant come from it, not from rules. It learns from the sentences of # BRUSH writers (even numbers); the other # are never shown to it, they are kept for the test.',
  'Lecture du suivi…': 'Reading progress…', 'Phrases mises de côté (jamais apprises)': 'Held-out sentences (never learned)',
  'Phrases apprises': 'Learned sentences', 'Plus bas = mieux': 'Lower = better', "Ce qu'il écrit maintenant": 'What it writes now',
  "Trois personnes de l'entraînement, chacune avec son empreinte de style. Le dessin se refait tout seul à chaque époque finie. Il a appris sur des phrases en anglais : les lettres accentuées lui sont inconnues.":
    'Three training writers, each with their own style fingerprint. The drawing redraws itself after each finished epoch. It learned from English sentences: accented letters are unknown to it.',
  'Phrase à écrire': 'Sentence to write', 'Soin': 'Care', 'Autres personnes': 'Other writers', 'Perte par époque': 'Loss per epoch',
  'Époque': 'Epoch', 'époque': 'epoch', 'époques': 'epochs', 'sur': 'of', 'par époque': 'per epoch', 'fin vers': 'ends around',
  'en pause': 'paused', 'demain': 'tomorrow', 'Fini': 'Done', 'Personne': 'Writer', 'Serveur injoignable.': 'Server unreachable.',
  "Pas encore d'époque finie : la première arrive dans une vingtaine de minutes.": 'No epoch finished yet: the first one comes in about twenty minutes.',
  "Le réseau n'a encore fini aucune époque.": 'The network has not finished any epoch yet.', 'Le réseau écrit…': 'The network is writing…',
  'Écriture impossible :': 'Cannot write:',
  'Époque # sur # · # min par époque · fin vers #:#': 'Epoch # of # · # min per epoch · ends around #:#',
  'Époque # sur # · # min par époque · fin vers #:# (demain)': 'Epoch # of # · # min per epoch · ends around #:# (tomorrow)',
  'Époque # sur # · # min par époque · en pause': 'Epoch # of # · # min per epoch · paused', 'Fini : # époques.': 'Done: # epochs.',
  'Personne # · époque #': 'Writer # · epoch #', 'époque #': 'epoch #', 'Époque # : #': 'Epoch #: #',
  // ---------- Menu et cadre
  'Tableau de bord': 'Dashboard', 'Écriture': 'Handwriting', 'Écrire': 'Write', 'Notes neuronales': 'Neural scores', 'Entraînement': 'Training',
  'Temps total pour écrire la phrase': 'Total time to write the sentence',
  'Part du temps passé stylo levé': 'Share of time with the pen lifted',
  "Durée médiane d'un trait, stylo posé": 'Median duration of a stroke, pen down',
  "Durée médiane d'un relevé, entre deux traits": 'Median duration of a pen lift, between two strokes',
  'Nombre de levers de stylo par lettre': 'Pen lifts per letter',
  'Vitesse du stylo posé': 'Pen speed while down',
  "À-coups de vitesse par taille d'encre (plus bas = plus fluide)": 'Speed jolts per size of ink (lower = smoother)',
  'Hauteur des petites lettres, comparée au guide': 'Height of small letters, compared with the guide',
  'Hauteur du bas des lettres au-dessus de la ligne bleue': 'Height of the letter bottoms above the blue line',
  'Combien le bas des lettres ondule autour de ta ligne': 'How much the letter bottoms wave around your line',
  'La ligne monte (+) ou descend (−)': 'The line rises (+) or falls (−)',
  'Pente des traits qui descendent ; + = penche à droite': 'Slant of the downstrokes; + = leans right',
  "Largeur moyenne d'une lettre": 'Average width of a letter',
  "Espace médian entre deux morceaux d'un même mot": 'Median gap between two pieces of one word',
  'Espace médian entre deux mots': 'Median gap between two words',
  'Où commence la phrase, depuis le bord gauche': 'Where the sentence starts, from the left edge',
  'Nouvelle séance': 'New session',
  'Séance': 'Session',
  'Mesures, pendant que tu écris': 'Measures, while you write',
  'Mesure': 'Measure',
  'Cet essai': 'This try',
  "L'autre essai": 'The other try',
  'Écart': 'Gap',
  'Toi contre le réseau': 'You against the network',
  'Mesurer le réseau': 'Measure the network',
  'Toi': 'You',
  'Ta variation': 'Your variation',
  'Réseau, ton écriture': 'Network, your handwriting',
  'Réseau, écriture de base': 'Network, default handwriting',
  'vert = dans ta marge, rouge = en dehors': 'green = within your margin, red = outside',
  'Écris la phrase : les mesures apparaissent après chaque trait.': 'Write the sentence: the measures appear after each stroke.',
  "Ta variation naturelle : de combien tes deux essais d'une même phrase diffèrent (médiane sur les 10 phrases). Le réseau écrit les mêmes phrases 5 fois ; il est dans ta marge si son écart avec toi ne dépasse pas ta propre variation. Le réseau n'a pas d'horloge : le temps se compare seulement entre tes essais.": 'Your natural variation: how much your two tries of the same sentence differ (median over the 10 sentences). The network writes the same sentences 5 times; it is within your margin if its gap with you does not exceed your own variation. The network has no clock: time is only compared between your tries.',
  '# guide': '# guide',
  '# taille': '# size',
  '# tailles/s': '# sizes/s',
  '# ms': '# ms',
  '# °': '#°',
  '# s': '# s',
  '# %': '#%',
  'Ton écriture': 'Your handwriting', 'Ton empreinte seule': 'Your fingerprint alone', 'Empreinte + allure': 'Fingerprint + allure', 'Écriture de base': 'Default handwriting',
  'Ton allure :': 'Your allure:', 'pente': 'slant', 'ondulation': 'waviness', 'montée': 'rise', 'liaisons': 'joins',
  "Ton allure : 4 nombres mesurés sur tes phrases (pente, ondulation, montée de la ligne, part de lettres attachées), appliqués autour du réseau ; les formes restent les siennes. Réglée sur 5 phrases et vérifiée sur les 5 autres, puis l'inverse. Compte environ 8 minutes.":
    'Your allure: 4 numbers measured on your sentences (slant, waviness, rise of the line, share of joined letters), applied around the network; the shapes stay its own. Fitted on 5 sentences and checked on the other 5, then the other way round. Takes about 8 minutes.',
  'Récupéré depuis le disque :': 'Recovered from disk:', 'Phrases': 'Sentences', '← Précédente': '← Previous', 'Suivante →': 'Next →', 'Télécharger une copie': 'Download a copy',
  'Enregistré sur le disque à': 'Saved to disk at', 'Pas enregistré sur le disque : le serveur ne répond pas': 'Not saved to disk: the server does not answer',
  "10 phrases, chacune deux fois : la seconde série vient après la première, pour mesurer combien ton écriture varie d'elle-même. Écris à ton rythme, sans minuteur.":
    '10 sentences, each twice: the second round comes after the first, to measure how much your handwriting varies from itself. Write at your own pace, no timer.',
  'Comparer': 'Compare', 'Le réseau écrit la même phrase': 'The network writes the same sentence', 'Autre essai': 'Another try',
  "Écris d'abord la phrase toi-même, sans regarder le réseau ; même lignes que plus haut.": 'Write the sentence yourself first, without looking at the network; same lines as above.',
  'Ta main': 'Your hand', 'Le réseau, avec ton écriture': 'The network, with your handwriting', "Le réseau, avec l'écriture de base": 'The network, with the default handwriting',
  'Le réseau, avec ton écriture (pas encore apprise)': 'The network, with your handwriting (not learned yet)', 'Le réseau écrit…': 'The network is writing…',
  'Réseau seul, sans contrôleur, soin #.': 'Network alone, no controller, care #.', 'Phrase à écrire': 'Sentence to write', 'Ta phrase': 'Your sentence', 'Minuteur # s': '#-second timer', 'Part quand le stylo touche la case, puis passe tout seul à la lettre suivante': 'Starts when the pen touches the box, then moves on to the next letter by itself', 'Effacer': 'Clear', 'Écris': 'Write', '#re fois': '#st time', '#e fois': '#nd time', 'Tout est écrit.': 'All written.',
  '← Précédent': '← Back', 'Suivant →': 'Next →', "Nom de l'écriture": 'Handwriting name', 'Apprendre mon écriture': 'Learn my handwriting',
  "Chaque caractère deux fois, posé sur la ligne bleue ; les petites lettres montent jusqu'à la ligne pointillée. Un stylet ou le doigt marche mieux que la souris.":
    'Each character twice, sitting on the blue line; small letters reach the dotted line. A stylus or a finger works better than a mouse.',
  'Tes lettres restent sur cet ordinateur, jamais publiées.': 'Your letters stay on this computer and are never published.',
  'Le réseau ne change pas : on apprend seulement ton empreinte de style, 24 nombres par réseau.':
    'The network does not change: only your style fingerprint is learned, 24 numbers per network.',
  'Apprentissage… préparation, # lettres en tout': 'Learning… preparing, # letters in all',
  'Apprentissage… réseau # / # : # lettres, # lettres en tout': 'Learning… network # / #: # letters, # letters in all',
  'Écriture apprise :': 'Handwriting learned:', "L'essayer dans Écrire →": 'Try it in Write →', "Case d'écriture": 'Writing box',
  'Personne imitée (UJI)': 'Imitated person (UJI)',
  'Lettres attachées': 'Joined-up letters', 'Dans le réseau': 'Inside the network', 'Morpion': 'Gomoku', 'Jouer': 'Play', 'Pensée dessinée': 'Drawn reasoning',
  'Labo': 'Lab', "Carnet d'expériences": 'Experiment log', 'Documentation': 'Documentation', 'Pages': 'Pages',
  'écriture · morpion · recherche': 'handwriting · gomoku · research', 'Gérer le menu': 'Customise menu', 'Terminé': 'Done',
  'Gérer le menu (# cachée)': 'Customise menu (# hidden)', 'Gérer le menu (# cachées)': 'Customise menu (# hidden)',
  'Monter': 'Move up', 'Descendre': 'Move down', 'Cacher cette page': 'Hide this page', 'Afficher cette page': 'Show this page',
  'Entraînement…': 'Training…', 'Rien ne tourne': 'Nothing running', 'Groupe # · tour #/#': 'Group # · round #/#', 'Groupe #': 'Group #',
  'Écriture : Arrêté': 'Handwriting: Stopped', 'Écriture : Aucun': 'Handwriting: None', 'Écriture : Validé': 'Handwriting: Validated',
  'Écriture : Sans nouvelles': 'Handwriting: No news', 'Écriture : Serveur injoignable': 'Handwriting: Server unreachable',
  'Écriture : Apprentissage': 'Handwriting: Learning', 'Écriture : Préparation': 'Handwriting: Preparing', 'Écriture : Examen': 'Handwriting: Exam',
  'Écriture : Non validé': 'Handwriting: Not validated', 'Écriture : Test du réseau seul': 'Handwriting: Testing the network alone',
  'Écriture : Auto-entraînement': 'Handwriting: Self-training', 'Écriture : Test avec contrôleur': 'Handwriting: Test with controller',
  'Préparation': 'Preparing', 'Apprentissage': 'Learning', 'Test du réseau seul': 'Testing the network alone', 'Auto-entraînement': 'Self-training',
  'Test avec contrôleur': 'Test with controller', 'Examen': 'Exam', 'Validé': 'Validated', 'Non validé': 'Not validated', 'Arrêté': 'Stopped',
  'Aucun': 'None', 'aucun': 'none', 'Sans nouvelles': 'No news', 'Serveur injoignable': 'Server unreachable', 'serveur injoignable': 'server unreachable',
  'Chargement…': 'Loading…', 'Détail →': 'Details →', 'Suivre en direct →': 'Follow live →', 'Atelier complet →': 'Full workshop →',
  'Voir les étapes →': 'See the stages →', 'Voir dans le réseau →': 'See inside the network →', 'Suivant →': 'Next →', '← Précédent': '← Previous',

  // ---------- Titres d'onglets
  'Tableau de bord · neural-handwriting': 'Dashboard · neural-handwriting', 'Écrire · neural-handwriting': 'Write · neural-handwriting',
  'Notes neuronales · neural-handwriting': 'Neural scores · neural-handwriting', 'Entraînement · neural-handwriting': 'Training · neural-handwriting',
  'Lettres attachées · neural-handwriting': 'Joined-up letters · neural-handwriting', 'Dans le réseau · neural-handwriting': 'Inside the network · neural-handwriting',
  "Carnet d'expériences · neural-handwriting": 'Experiment log · neural-handwriting', 'Comment ça marche · neural-handwriting': 'How it works · neural-handwriting',
  'Morpion à # · neural-handwriting': 'Gomoku · neural-handwriting', 'Pensée dessinée · neural-handwriting': 'Drawn reasoning · neural-handwriting',

  // ---------- Tableau de bord
  "Le labo d'un coup d'œil : l'écriture au stylo (réseau seul, sans contrôleur) et la pensée dessinée au morpion.":
    'The lab at a glance: pen handwriting (network alone, no controller) and drawn reasoning in gomoku.',
  'réseau seul, moyenne des caractères': 'network alone, average over characters', '# / # au niveau humain': '# / # at human level',
  'à # % ou plus': 'at #% or more', 'sous # %': 'below #%', 'le plus faible': 'the weakest', 'le plus difficile': 'the hardest',
  'Rien sous # %.': 'Nothing below #%.', 'Sous # % :': 'Below #%:', 'Essai rapide': 'Quick try', 'Texte': 'Text', 'Contrôleur': 'Controller',
  'réseau seul': 'network alone', 'Réseau seul': 'Network alone', 'réseau + contrôleur': 'network + controller', 'Réseau + contrôleur': 'Network + controller',
  'Les quatre réseaux': 'The four networks', 'Réseau': 'Network', 'Caract.': 'Chars', 'Niveau humain': 'Human level', 'Le plus faible': 'Weakest',
  'Minuscules': 'Lowercase', 'Majuscules': 'Uppercase', 'Chiffres': 'Digits', 'Ponctuation et accents': 'Punctuation and accents', 'Ponctuation': 'Punctuation',
  'Chaque réseau : LSTM de # neurones, mélange de # gaussiennes, environ # paramètres.': 'Each network: #-unit LSTM, mixture of # Gaussians, about # parameters.',
  'Pensée dessinée · morpion à #': 'Drawn reasoning · gomoku',
  "Une IA de morpion coupée en deux : une partie dessine, l'autre décide en ne voyant que le dessin. Le dessin dit-il vraiment ce qui décide le coup ?":
    'A gomoku AI split in two: one part draws, the other decides by seeing only the drawing. Does the drawing really show what decides the move?',
  'Jouer contre le moteur': 'Play against the engine', 'Toutes les fiches': 'All experiment sheets', 'Étape': 'Stage', 'Ce que voit le décideur': 'What the decider sees',
  'Même coup que le moteur': 'Same move as the engine', 'Contre profondeur #': 'Against depth #', "Ce qu'on en retient": 'Takeaway',
  'Témoin': 'Baseline', "Dessiner ce qu'il voit": 'Draw what it sees', 'Jouer sur son schéma': 'Play from its diagram', 'Marques libres': 'Free marks',
  'Marques floues puis nettes': 'Blurred then sharp marks', 'Flèche interdite': 'Arrow forbidden', 'la grille': 'the board', '(on note le dessin)': '(the drawing is scored)',
  'les lignes, sans les pions': 'the lines, without the stones', 'les lignes + # marques': 'the lines + # marks', 'idem': 'same',
  "joue au premier coup d'œil, sans calculer": 'plays at first glance, without search', '# % des schémas parfaits': '#% of diagrams perfect',
  'ne sait pas quelle case du # est vide': 'does not know which square of the four is empty',
  'il montre des pions, marques surtout décoratives': 'it points at stones; marks mostly decorative',
  "invente la flèche « je joue ici » ; le flou cache de l'information": 'invents an "I play here" arrow; the blur hides information',
  'la règle a fuité la réponse : il lit le trou': 'the rule leaked the answer: it reads the hole',
  "Aucun entraînement suivi pour l'instant.": 'No training followed for now.', 'Lance-en un dans un terminal, la page le suivra tout seul :': 'Start one in a terminal; the page will follow it on its own:',
  'tour': 'round', 'erreur': 'error', '(# caractères)': '(# characters)', '· groupe #': '· group #',
  'Témoin arrêté à la main : la conclusion de l\'essai avec les virages était déjà claire.': 'Baseline stopped by hand: the conclusion of the turning-points trial was already clear.',

  // ---------- Écrire
  'Chaque caractère est tracé par le réseau, un mouvement à la fois. Coupe le contrôleur pour voir le réseau seul.':
    'Every character is drawn by the network, one movement at a time. Turn the controller off to see the network alone.',
  'Texte à écrire': 'Text to write', 'Écris quelque chose…': 'Write something…', 'Tout afficher': 'Show all', 'Enregistrer en SVG': 'Save as SVG',
  'Réglages': 'Settings', 'Il repose le stylo et fait recommencer les ratés': 'It puts the pen back down and makes it redo failures',
  'Attacher les lettres': 'Join the letters', "Le réseau des liaisons relie les lettres d'un même mot": 'The joining network connects the letters of a word',
  'Soin': 'Care', 'Idées': 'Ideas', 'Le texte tracé par le réseau': 'The text drawn by the network', 'Texte écrit par le réseau': 'Text written by the network',
  'Bonjour tout le monde': 'Hello world', 'Le chat dort au soleil.': 'The cat sleeps in the sun.', 'Rendez-vous à #h# ?': 'See you at #:#?',
  'PORTEZ CE VIEUX WHISKY': 'THE QUICK BROWN FOX', 'Il fait #° à Nice.': 'It is #° in Nice.',
  'Le test à l\'œil': 'The eye test', 'Chaque mot est écrit # fois. Note chaque essai : le groupe est validé au-dessus de # %.':
    'Each word is written # times. Score each attempt: the group is validated above #%.',
  'Recommencer le test': 'Restart the test', '# bien écrits sur #': '# written well out of #', 'Tape un texte à écrire.': 'Type a text to write.',
  'Pas encore appris :': 'Not learned yet:', 'Le serveur ne répond pas. Relance Lancer.bat.': 'The server is not responding. Restart Lancer.bat.',
  'Coupé : le réseau écrit seul, sans aide': 'Off: the network writes alone, with no help', 'groupe validé': 'group validated', 'il faut plus de # %': 'more than #% is needed',

  // ---------- Notes neuronales
  'Réseau seul, sans contrôleur, notés par deux juges. Objectif : tout au vert.': 'Network alone, no controller, scored by two judges. Goal: everything green.',
  'Réseau affiché': 'Network shown', 'Réseaux validés': 'Validated networks', 'au niveau humain': 'at human level', 'caractères à # % ou plus': 'characters at #% or more',
  'caractères sous # %': 'characters below #%', 'Tous': 'All', 'Du plus faible au plus fort': 'Weakest first', 'Sous # % : à corriger': 'Below #%: to fix',
  '# caractère, du plus faible au plus fort': '# character, weakest first', '# caractères, du plus faible au plus fort': '# characters, weakest first',
  'Choisis un caractère pour voir ses tracés et pourquoi il rate.': 'Pick a character to see its samples and why it fails.',
  "Il l'écrit seul : objectif atteint.": 'It writes it alone: goal reached.', 'Presque : quelques ratés à corriger.': 'Almost: a few failures to fix.',
  'Il a encore besoin du contrôleur.': 'It still needs the controller.', 'Vraies personnes': 'Real people', 'Essai': 'Trial',
  'Au niveau humain : lu aussi bien que de vraies personnes, avec les mêmes juges.': 'At human level: read as well as real people, by the same judges.',
  'Sous le niveau humain : # % de la note de vraies personnes.': 'Below human level: #% of the score of real people.',
  'Tracés et causes de': 'Samples and causes from', "l'essai": 'the trial', 'du réseau validé': 'the validated network',
  'Mêmes hasards pour les deux réseaux : le n°# de l\'un et le n°# de l\'autre partent des mêmes tirages.': 'Same randomness for both networks: sample # of one and sample # of the other start from the same draws.',
  'Pourquoi il rate': 'Why it fails', '(# sur # tracés)': '(# out of # samples)', 'Aucun raté sur # tracés.': 'No failure out of # samples.', 'Aucun raté.': 'No failure.',
  'Ses tracés, sans aide': 'Its samples, unassisted', "Dans l'ordre": 'In order', 'Ratés seulement': 'Failures only',
  'Les premiers ratés parmi les # tracés.': 'The first failures among the # samples.',
  "Les # premiers tracés sur #, dans l'ordre : un échantillon fidèle.": 'The first # samples out of #, in order: a faithful sample.',
  'Chaque numéro désigne toujours le même tracé. En rouge, les ratés ; en vert, les réussis ; le point marque où le stylo se pose.':
    'Each number always refers to the same sample. Red: failures; green: successes; the dot marks where the pen lands.',
  'Le voir écrire seul': 'Watch it write alone', 'Regarder dans le réseau': 'Look inside the network',
  '(# sur # ratés)': '(# out of # failures)', 'aucun raté dans les # tracés du bilan (la note vient de l\'examen sur #)': 'no failure in the # report samples (the score comes from the exam on #)',
  'cause pas encore calculée : python -m ecriture.bilan': 'cause not computed yet: python -m ecriture.bilan',
  "Le détail des tracés n'est pas encore calculé : lance": 'Sample details are not computed yet: run', 'Aucun : tout est au vert.': 'None: everything is green.',
  'oublie de lever le stylo': 'forgets to lift the pen', 'trait en trop': 'extra stroke', 'trait manquant': 'missing stroke', 'forme d\'une étape': 'shape of a step',
  'refusé par les juges': 'rejected by the judges', 'ressemble à un autre caractère': 'looks like another character', "s'arrête trop tôt": 'stops too early',
  'tracé trop long': 'stroke too long', 'trait suivant mal placé': 'next stroke misplaced', "ne s'arrête pas": 'does not stop', 'rien de connu': 'nothing notable',
  'Les autres caractères restent ceux des réseaux validés.': 'The other characters stay those of the validated networks.',

  // ---------- Entraînement (écriture)
  'Suivi en direct de': 'Live view of', 'La page suit tout seul l\'entraînement lancé dans un terminal. Par exemple :': 'The page follows the training started in a terminal on its own. For example:',
  'Aucun entraînement suivi': 'No training followed', 'En ce moment': 'Right now', 'Groupe': 'Group', 'Caractères': 'Characters', 'Tour': 'Round', 'Phase': 'Phase',
  'Durée': 'Duration', 'Commande': 'Command', 'apprentissage rapide': 'fast learning', 'apprentissage fin': 'fine learning', 'lettres bloquées seules': 'stuck letters alone',
  'lettres seules': 'letters alone', 'Avancement du tour': 'Round progress', 'Journal': 'Log', 'Rien pour l\'instant.': 'Nothing yet.',
  "Il charge les vrais gestes et entraîne les deux juges qui noteront les tracés. Ça prend quelques minutes, avant le premier tour.":
    'It loads the real gestures and trains the two judges that will score the samples. It takes a few minutes, before the first round.',
  "Il travaille d'abord seules les lettres bloquées, puis les assemblera avec les autres.": 'It first works on the stuck letters alone, then will merge them with the others.',
  "Le réseau seul a dépassé # % : il refait le test avec le contrôleur, la note qui décide de la validation.":
    'The network alone passed #%: it retakes the test with the controller, the score that decides validation.',
  'Trois tours de suite au-dessus de # % : examen final sur des tracés neufs.': 'Three rounds in a row above #%: final exam on fresh samples.',
  'Terminé : le groupe est validé et enregistré dans modeles/.': 'Done: the group is validated and saved in modeles/.',
  'Terminé sans validation : une lettre est restée sous # %. Les essais de chaque tour sont gardés dans modeles/essais/.':
    'Finished without validation: one letter stayed below #%. Every round\'s trials are kept in modeles/essais/.',
  'Arrêté avant la fin (Ctrl+C ou erreur). On peut reprendre au dernier tour enregistré.': 'Stopped before the end (Ctrl+C or error). It can resume from the last saved round.',
  "Auto-entraînement : il écrit seul # fois chaque caractère qui a une indication de forme (#, #…). On garde ses tracés reconnus par les juges, conformes à tes indications et de taille normale (garde-fou contre la dérive) ; il s'entraînera aussi dessus pendant les # prochains tours.":
    'Self-training: it writes # times, alone, every character that has a shape hint (#, #…). We keep the samples recognised by the judges, matching your hints and of normal size (a guard against drift); it will also train on them for the next # rounds.',
  ': il ne corrige plus rien. Il trace chaque lettre # fois sans aide, et les juges notent.': ': it no longer corrects anything. It draws each letter # times unassisted, and the judges score.',
  'Après le premier tour.': 'After the first round.', 'Au premier tour.': 'At the first round.', 'Après le premier passage.': 'After the first pass.',
  'Pour valider le groupe': 'To validate the group', 'Au moins # tours (sauf reprise)': 'At least # rounds (unless resumed)',
  'Examen : chaque lettre au-dessus de # % sur # tracés neufs': 'Exam: every letter above #% on # fresh samples',
  'Réseau seul au-dessus de # % en moyenne, pour lancer le test avec contrôleur': 'Network alone above #% on average, to start the test with controller',
  'Chaque lettre au-dessus de # % avec contrôleur, # tours de suite': 'Every letter above #% with controller, # rounds in a row',
  'Affinage pour le réseau seul : lever, reposer et s\'arrêter comptent': 'Fine-tuning for the network alone: lifting, landing and stopping count',
  'Affinage pour le réseau seul : lever, reposer et s\'arrêter comptent # fois plus.': 'Fine-tuning for the network alone: lifting, landing and stopping count # times more.',
  'plus. Le contrôleur n\'est pas utilisé.': 'more. The controller is not used.', 'Chaque lettre au-dessus de # %': 'Every letter above #%',
  'sans contrôleur': 'without controller', ', # tours de suite': ', # rounds in a row', 'Dernier examen': 'Last exam', 'Lettre': 'Letter', 'Seul': 'Alone',
  'Est-ce qu\'il apprend encore ?': 'Is it still learning?', 'Erreur moyenne par tour': 'Average error per round', 'Réseau seul : note moyenne par tour': 'Network alone: average score per round',
  "L'erreur doit descendre : le réseau est de moins en moins surpris par les vrais gestes. La note seul doit monter vers la ligne verte (# %).":
    'The error must go down: the network is less and less surprised by the real gestures. The alone score must rise towards the green line (#%).',
  "L'écart avec les vrais gestes. Seule la descente compte : le nombre peut être négatif.": 'The gap with the real gestures. Only the downward trend matters: the number can be negative.',
  'Du premier coup, sans contrôleur. Plus c\'est haut, mieux c\'est.': 'First try, no controller. Higher is better.',
  'Chaque lettre, tour après tour': 'Every letter, round after round',
  'Note du réseau seul (# tracés par lettre). Une ligne qui reste rouge : la lettre bloque. Une case qui redevient rouge : il a oublié en apprenant une autre lettre.':
    'Score of the network alone (# samples per letter). A row that stays red: the letter is stuck. A cell that turns red again: it forgot while learning another letter.',
  'Ce qu\'il écrit': 'What it writes', 'Ce qu\'il écrit maintenant': 'What it writes now',
  'Un tracé par lettre, sans contrôleur, avec les poids de la fin du dernier tour. La couleur est la note du tour.':
    'One sample per letter, no controller, with the weights from the end of the last round. The colour is the round score.',
  'Qui revient le plus souvent': 'What comes back most often',
  'Part de chaque lettre dans les lots de ce tour. Après chaque test, une lettre ratée revient plus souvent : c\'est la correction ciblée.':
    'Share of each letter in this round\'s batches. After each test, a failed letter comes back more often: targeted correction.',
  'Un pas d\'apprentissage au ralenti': 'One learning step in slow motion', 'Tirer un lot de # vrais gestes': 'Draw a batch of # real gestures',
  'Les lettres ratées sont tirées plus souvent. Chaque geste est un peu étiré et penché, pour qu\'il n\'apprenne pas par cœur.':
    'Failed letters are drawn more often. Each gesture is slightly stretched and slanted, so that it does not learn by heart.',
  'Prédire chaque mouvement': 'Predict every movement',
  'Pour chaque point du geste, le réseau dit où il pense que le stylo va ensuite (# zones) et s\'il va lever le stylo.':
    'For each point of the gesture, the network says where it thinks the pen goes next (# zones) and whether it will lift the pen.',
  'Mesurer l\'erreur': 'Measure the error', 'À quel point il s\'attendait au vrai mouvement. Plus il était surpris, plus l\'erreur est grande.':
    'How much it expected the real movement. The more surprised, the bigger the error.',
  'Rétropropagation dans le temps': 'Backpropagation through time',
  "L'erreur remonte du dernier point au premier : chaque poids reçoit sa part de responsabilité.": 'The error flows back from the last point to the first: every weight gets its share of blame.',
  'Corriger les poids (Adam)': 'Correct the weights (Adam)',
  'Chacun des ~# poids bouge un peu dans le bon sens. Une copie lissée garde une version stable pour écrire.':
    'Each of the ~# weights moves a little in the right direction. A smoothed copy keeps a stable version for writing.',
  "Après # tours de suite au-dessus de # % : # tracés neufs par lettre, jamais utilisés pour décider.": 'After # rounds in a row above #%: # fresh samples per letter, never used to decide.',
  "Il trace # fois chaque lettre, sans aide. Les deux juges notent : c'est la note neuronale.": 'It draws each letter # times, unassisted. The two judges score: that is the neural score.',
  'Seulement si le réseau seul dépasse # % en moyenne. Cette note sert à décider si le groupe est validé.':
    'Only if the network alone exceeds #% on average. This score decides whether the group is validated.',
  'Un entraînement ne remplace un réseau validé que s\'il passe l\'examen. Les essais de chaque tour vont dans':
    'A training run only replaces a validated network if it passes the exam. Every round\'s trials go into',
  'test seul': 'alone test', 'test avec contrôleur': 'test with controller', 'Fin du tour': 'End of round', 'fin du tour': 'end of round', 'fin du tour #': 'end of round #',
  'Sans nouvelles depuis plus de # min': 'No news for more than # min', 'Sans nouvelles depuis # min #': 'No news for # min #', 'Sans nouvelles depuis # s': 'No news for # s',
  'Sans nouvelles depuis # h #': 'No news for # h #',
  ' (grandes corrections)': ' (large corrections)', ' (retouches fines)': ' (fine touches)',
  'Tour # : erreur #, réseau seul #%, sous # % : #': 'Round #: error #, network alone #%, below #%: #',
  'Tour # : erreur #, réseau seul #%, toutes les lettres au-dessus de # %.': 'Round #: error #, network alone #%, every letter above #%.',
  'Juges prêts. Le réseau part de groupe_#_moments_#_auto_suite_tour_#.npz ; il apprend #.': 'Judges ready. The network starts from groupe_#_moments_#_auto_suite_tour_#.npz; it learns #.',
  'Préparation : chargement des exemples et des deux juges.': 'Preparing: loading the examples and the two judges.',
  'Il a écrit # fois chaque caractère ; gardés (juges + indications) : # #.': 'It wrote each character # times; kept (judges + hints): # #.',
  'Exemples d\'écriture conformes aux indications : # #/#, # #/#': 'Handwriting samples matching the hints: # #/#, # #/#',
  'Affinage du réseau validé, # tours, pas fin ; ces instants pèsent # fois plus dans les gradients (les pertes affichées restent non pondérées).':
    'Fine-tuning the validated network, # rounds, small step; these moments weigh # times more in the gradients (displayed losses stay unweighted).',
  '# min #': '# min #', '# derniers tours': 'last # rounds', '#, # derniers tours': '#, last # rounds',
  'reprend le groupe # au tour #, en apprentissage fin': 'resumes group # at round #, in fine learning', 'reprend le groupe # au tour #, et travaille d\'abord le f seul': 'resumes group # at round #, and first works on f alone',
  'apprend les majuscules depuis les minuscules': 'learns uppercase from lowercase', 'continuer': 'continue', 'lots de': 'batches of',

  // ---------- Lettres attachées
  'Le réseau qui attache les lettres entre elles : son entraînement en direct.': 'The network that joins the letters together: its training, live.',
  'Aucun entraînement pour le moment.': 'No training at the moment.',
  'Les groupes de liaisons # à # sont déjà appris : la case « Attacher les lettres » de la page': 'Joining groups # to # are already learned: the "Join the letters" box on the',
  "s'en sert.": 'page uses them.', 'Pour suivre un entraînement ici, lance-le dans un terminal :': 'To follow a training run here, start it in a terminal:',
  'pour refaire l\'examen du dernier).': 'to retake the exam of the last one).', '(ou': '(or',
  'Terminé : groupe validé par les juges.': 'Done: group validated by the judges.', 'Terminé : groupe pas encore validé par les juges.': 'Done: group not yet validated by the judges.',
  'Arrêté : plus de nouvelles depuis un quart d\'heure.': 'Stopped: no news for a quarter of an hour.', "Entraînement fini. Les juges font passer l'examen.": 'Training finished. The judges are giving the exam.',
  'Liaisons réussies': 'Successful joins', 'Chaque paire de lettres': 'Every pair of letters',
  "Sur # essais, combien arrivent au bon endroit, au tour #. Plus c'est foncé, mieux c'est. À gauche la première lettre, en haut la suivante.":
    'Out of # attempts, how many reach the right spot, at round #. Darker is better. First letter on the left, next letter on top.',
  'Les lettres restent les mêmes. Seules les liaisons, en bleu, changent d\'un tour à l\'autre. Il écrit ici sans contrôleur.':
    'The letters stay the same. Only the joins, in blue, change from one round to the next. It writes here without controller.',
  'Liaison en cours': 'Join in progress', 'Ce qui compte pour lui': 'What matters to it',
  'On lui cache une information et on regarde de combien il se trompe en plus. Barre longue : il s\'en sert beaucoup. Presque rien : il s\'en passe.':
    'We hide one piece of information and look at how much more it gets wrong. Long bar: it uses it a lot. Almost nothing: it does without.',
  'La même liaison, tracée par le réseau. Un rond par neurone : bleu s\'il est positif, rouge s\'il est négatif, gris s\'il est au repos. Clique sur un neurone pour le suivre.':
    'The same join, drawn by the network. One circle per neuron: blue if positive, red if negative, grey at rest. Click a neuron to follow it.',
  'Les # neurones pendant qu\'il trace': 'The # neurons while it draws', 'Voir les poids bruts (pour la curiosité, il n\'y a rien à y juger à l\'œil)': 'See the raw weights (for curiosity; there is nothing to judge by eye)',
  'Passe la souris sur l\'image pour lire un poids.': 'Hover over the image to read a weight.', 'Les poids que ce pas voulait le plus corriger': 'The weights this step most wanted to correct',
  'Image des poids de la mémoire, une ligne par entrée, une colonne par neurone et par porte': 'Image of the memory weights, one row per input, one column per neuron and gate',
  "C'est un peu mieux.": 'It is a little better.', "Et la liaison finit ici.": 'And the join ends here.',
  "Elle n'a pas baissé : le pas aide les # liaisons ensemble, pas forcément celle-ci.": 'It did not go down: the step helps the # joins together, not necessarily this one.',
  "Il mise sur les zones bleues. Il pense s'arrêter là à # %.": 'It bets on the blue zones. It thinks it stops here with #% chance.',
  "Le vrai point est à # % de la hauteur d'un « x » du milieu de sa prédiction.": 'The real point is #% of an "x" height away from the middle of its prediction.',
  '#. Il prédit': '#. It predicts', '#. On montre le vrai geste': '#. We show the real gesture', "#. On mesure l'erreur": '#. We measure the error',
  '#. On corrige': '#. We correct', '#. Il réessaie': '#. It tries again', 'Les poids de ce tour ne sont pas disponibles.': "This round's weights are not available.",
  "Au tour #, il n'a encore rien corrigé. Avance d'un tour.": 'At round #, it has not corrected anything yet. Move forward one round.',
  'Au tour #, rien n\'a encore bougé : voici leur valeur.': 'At round #, nothing has moved yet: here is their value.',
  'Les # poids qui ont le plus bougé pendant ce tour, dans tout le réseau': 'The # weights that moved most during this round, in the whole network',
  'Les # poids les plus forts, dans tout le réseau': 'The # strongest weights, in the whole network',
  "L'image montre les # poids de la mémoire, un pixel par poids. Une ligne par entrée (de haut en bas : le geste, la lettre suivante, la première lettre, les # neurones), une colonne par neurone, pour ses quatre portes.":
    'The image shows the # memory weights, one pixel per weight. One row per input (top to bottom: the gesture, the next letter, the first letter, the # neurons), one column per neuron, for its four gates.',
  'dernier mouvement, de côté': 'last movement, sideways', 'dernier mouvement, en hauteur': 'last movement, vertical', 'stylo posé et creux à atteindre': 'pen down and dip to reach',
  'place à laisser à la lettre suivante': 'room to leave for the next letter', 'chemin restant de côté': 'remaining path sideways', 'position de côté': 'sideways position',
  'hauteur': 'height', 'hauteur restant à monter': 'height left to climb', "direction d'arrivée, de côté": 'arrival direction, sideways', "direction d'arrivée, en hauteur": 'arrival direction, vertical',
  'laisser entrer': 'let in', 'garder en mémoire': 'keep in memory', 'montrer': 'show', 'nouveau contenu': 'new content', 'chance': 'chance', 'largeur': 'width',
  'hauteur de zone': 'zone height', 'inclinaison': 'slant', 'lever le stylo': 'lift the pen', 'finir': 'finish', 'réglage de base': 'base setting', 'réserve': 'spare',
  'Liaisons': 'Joins', 'Lecture': 'Reading', 'Lecteur': 'Reader', 'Moteur': 'Engine', 'canal · #/#': 'canal · #/#', 'madame · #/#': 'madame · #/#', 'nuage · #/#': 'nuage · #/#',

  // ---------- Dans le réseau
  "Ses vraies valeurs, point par point : ce qu'il reçoit, sa mémoire, où il vise, ce qu'il décide.": 'Its real values, point by point: what it receives, its memory, where it aims, what it decides.',
  'Tracer': 'Draw', 'Tape un texte.': 'Type a text.', 'La lettre en cours de tracé, avec les zones visées par le réseau': 'The letter being drawn, with the zones the network aims at',
  'Point du tracé': 'Point of the drawing', 'Point du geste': 'Point of the gesture', '▶ Lecture': '▶ Play', 'Rejouer': 'Replay', 'Revoir depuis le début': 'Watch from the start',
  'Il reçoit': 'It receives', 'Sa mémoire': 'Its memory', 'Où aller': 'Where to go', 'Le stylo': 'The pen', 'Lettre :': 'Letter:', 'Dernier mouvement :': 'Last movement:',
  'Stylo :': 'Pen:', 'Position :': 'Position:', 'Lettre tracée à': 'Letter drawn at', ', trait n°': ', stroke no.', 'sommets et creux passés': 'peaks and dips passed',
  "en l'air": 'lifted', 'posé': 'down', '# neurones. Plus un point est foncé, plus le neurone est actif.': '# neurons. The darker a dot, the more active the neuron.',
  'Il garde': 'It keeps', 'de ses souvenirs et laisse entrer': 'of its memories and lets in', 'de nouveau.': 'new.',
  'Il hésite entre # zones et en tire une au sort, selon leur chance.': 'It hesitates between # zones and draws one at random, by their chance.',
  'Zone #': 'Zone #', 'zone #': 'zone #', 'Choisie :': 'Chosen:', 'Et après ce point ?': 'And after this point?', 'lever': 'lift', 'Décision :': 'Decision:',
  'Le contrôleur': 'The controller', 'Le réseau écrit seul : personne ne corrige ses poses ni ne le fait recommencer.': 'The network writes alone: nobody corrects its landings or makes it start over.',
  'Rien à vérifier ici. Il intervient à la fin de chaque étape.': 'Nothing to check here. It steps in at the end of each step.',
  'Pose corrigée': 'Landing corrected', ', sur le premier trait.': ', on the first stroke.', 'Refusé': 'Rejected', ' Il revient en arrière.': ' It goes back.',
  ': le tracé ressemble aux vrais exemples.': ': the drawing looks like the real examples.', ': le tracé est long, mais reste acceptable.': ': the drawing is long but still acceptable.',
  'la forme ou la longueur est trop loin des vrais exemples': 'the shape or length is too far from the real examples', 'elle ressemble plus à une autre lettre': 'it looks more like another letter',
  'Le journal de la lettre': 'The letter log', 'Il pose le stylo.': 'It puts the pen down.', 'Il repose le stylo.': 'It puts the pen back down.',
  'La lettre est finie.': 'The letter is finished.', 'La lettre est finie, validée par le contrôleur.': 'The letter is finished, validated by the controller.',
  'La lettre est finie, gardée telle quelle après # reprises.': 'The letter is finished, kept as is after # retries.', 'Le contrôleur valide l\'étape.': 'The controller validates the step.',
  'Il recommence la lettre depuis le début.': 'It starts the letter over.', 'faute de mieux, après # reprises.': 'for lack of better, after # retries.',
  'Schéma : ce qu\'il reçoit passe dans la mémoire LSTM, qui décide où aller et quoi faire du stylo': 'Diagram: what it receives goes into the LSTM memory, which decides where to go and what to do with the pen',
  'effacé par le contrôleur': 'erased by the controller', 'déjà tracé': 'already drawn', 'zones visées': 'target zones', 'pose corrigée': 'corrected landing',
  'le vrai geste': 'the real gesture', 'le vrai point suivant': 'the real next point', 'Maintenant': 'Now', 'point #': 'point #', 'point # / #': 'point # / #',

  // ---------- Carnet
  'Chaque essai : son hypothèse, son témoin, ses chiffres et ce qu\'on en retient, échecs compris.': 'Every trial: its hypothesis, its control, its numbers and the takeaway, failures included.',
  'Le but': 'The goal', 'Règles de travail': 'Working rules', "Ce qu'on a appris": 'What we learned', 'Où on en est': 'Where we stand', 'Expériences': 'Experiments',
  'Question': 'Question', 'Hypothèse': 'Hypothesis', 'Méthode': 'Method', 'Résultats': 'Results', 'Confirmé': 'Confirmed', 'En place': 'In place', 'Échec': 'Failure',
  'Diagnostic': 'Diagnosis', 'À faire': 'To do', 'Confirmés': 'Confirmed', 'Échecs': 'Failures', 'Diagnostics': 'Diagnoses', 'Tout': 'All',
  'Carnet illisible : vérifie ecriture/carnet.json.': 'Unreadable log: check ecriture/carnet.json.', 'Tous les réseaux': 'All networks',

  // ---------- Documentation
  'Comment marchent le réseau, le contrôleur, les juges et l\'entraînement.': 'How the network, the controller, the judges and the training work.', 'Sommaire': 'Contents',
  '#. Les données': '#. The data', '#. Un point à la fois': '#. One point at a time', '#. La mémoire': '#. The memory', '#. Où aller': '#. Where to go',
  '#. Apprendre': '#. Learning', '#. Le contrôleur': '#. The controller', '#. Les juges': '#. The judges', '#. Ce qui reste à faire': '#. What is left to do',
  'Les données : # personnes qui écrivent': 'The data: # people writing', 'Le réseau apprend sur': 'The network learns from',
  ': des lettres, chiffres et signes tracés au stylet par # personnes. Pour chaque caractère, on a le geste complet : la suite des positions du stylo, et les moments où il se lève.':
    ': letters, digits and signs drawn with a stylus by # people. For each character we have the full gesture: the sequence of pen positions, and when it lifts.',
  'Toutes les écritures sont mises à la même échelle, posées sur la même ligne. Les gestes sont redécoupés en petits pas réguliers : chaque lettre devient une suite de petits mouvements.':
    'All handwriting is brought to the same scale and placed on the same baseline. Gestures are resampled into small regular steps: each letter becomes a sequence of small movements.',
  "Le réseau ne voit jamais d'image. Il apprend": 'The network never sees an image. It learns', 'le mouvement': 'the movement', ', pas la forme finale.': ', not the final shape.',
  'Un point à la fois': 'One point at a time', 'Pour écrire une lettre, le réseau répète une seule question :': 'To write a letter, the network repeats a single question:',
  '« où va le stylo maintenant ? »': '"where does the pen go now?"', '. À chaque pas, il reçoit :': '. At each step, it receives:',
  "la lettre à écrire et l'écriture à imiter ;": 'the letter to write and the handwriting to imitate;', "son dernier mouvement, et si le stylo est posé ou en l'air ;": 'its last movement, and whether the pen is down or lifted;',
  'sa position, et où il en est dans la lettre (encre tracée, traits commencés, sommets et creux passés).': 'its position, and where it is in the letter (ink drawn, strokes started, peaks and dips passed).',
  'lettre, geste, position': 'letter, gesture, position', 'Mémoire LSTM': 'LSTM memory', '# neurones': '# neurons', '# zones possibles': '# possible zones',
  'continuer, lever, finir': 'continue, lift, finish', 'le mouvement choisi revient en entrée': 'the chosen movement comes back as input',
  'La mémoire : un LSTM': 'The memory: an LSTM', "Pour savoir où aller, il faut se souvenir de ce qu'on vient de faire : un": 'To know where to go, it must remember what it just did: an',
  'est un réseau avec une mémoire. À chaque pas, trois « portes » décident ce qu\'il oublie, ce qu\'il retient de nouveau, et ce qu\'il utilise pour décider.':
    'is a network with a memory. At each step, three "gates" decide what it forgets, what new it keeps, and what it uses to decide.',
  "Tout est écrit à la main en NumPy : les calculs vers l'avant, et la": 'Everything is written by hand in NumPy: the forward computations, and',
  'rétropropagation dans le temps': 'backpropagation through time', ", qui remonte les erreurs pas à pas jusqu'au début de la lettre.": ', which carries the errors back step by step to the start of the letter.',
  'Où aller : # zones et un tirage au sort': 'Where to go: # zones and a random draw', 'Le réseau ne donne pas une seule direction : il propose': 'The network does not give a single direction: it proposes',
  '# zones': '# zones', "(des gaussiennes), chacune avec sa chance. On en tire une au sort, puis un point dans cette zone. C'est ce qui rend l'écriture vivante : deux « a » ne sont jamais identiques.":
    '(Gaussians), each with its own chance. One is drawn at random, then a point inside that zone. This is what makes the handwriting alive: two "a"s are never identical.',
  'En même temps, trois sorties décident de la suite :': 'At the same time, three outputs decide what comes next:', 'continuer le trait, lever le stylo, ou finir': 'continue the stroke, lift the pen, or finish',
  'la lettre.': 'the letter.', 'Le réglage': 'The', 'resserre le tirage : à # %, il prend presque toujours la zone la plus sûre ; à # %, il se laisse aller.':
    'setting tightens the draw: at #%, it almost always picks the safest zone; at #%, it lets itself go.',
  'Apprendre, groupe par groupe': 'Learning, group by group',
  "Pour chaque vrai geste, on mesure à quel point le réseau s'attendait au mouvement réel. Les erreurs remontent dans le réseau et corrigent ses ~# nombres, avec l'algorithme Adam.":
    'For each real gesture, we measure how much the network expected the real movement. The errors flow back through the network and correct its ~# numbers, with the Adam algorithm.',
  '# à #': '# to #', 'un seul, qui révise les anciennes lettres': 'a single one, which reviews the old letters', 'les # majuscules': 'the # uppercase letters', 'à part': 'separate',
  'les chiffres': 'the digits', 'ponctuation et accents': 'punctuation and accents',
  'Les lettres accentuées ne sont pas apprises : « é » est un « e » plus un accent, tous deux tracés par le réseau.': 'Accented letters are not learned: "é" is an "e" plus an accent, both drawn by the network.',
  'Le contrôleur : un filet de sécurité': 'The controller: a safety net', "Le contrôleur n'est": 'The controller is', 'pas': 'not',
  'un réseau de neurones : c\'est du code. Il connaît le plan de chaque lettre, tiré des vrais exemples (ses étapes, leur forme, sa longueur). Il intervient de deux façons :':
    'a neural network: it is plain code. It knows the plan of each letter, taken from the real examples (its steps, their shape, its length). It steps in in two ways:',
  'Il repose le stylo': 'It puts the pen back down', ': quand le réseau lève le stylo au milieu d\'une lettre, le contrôleur calcule où le reposer.': ': when the network lifts the pen in the middle of a letter, the controller computes where to put it back down.',
  'Il fait recommencer': 'It makes it start over', ': une étape mal formée est effacée et le réseau la refait, jusqu\'à # fois.': ': a badly formed step is erased and the network redoes it, up to # times.',
  "Toute l'encre vient du réseau. Mais avec le contrôleur, une partie de la réussite vient des règles. C'est pourquoi les": 'All the ink comes from the network. But with the controller, part of the success comes from the rules. That is why the',
  'notes neuronales': 'neural scores', 'mesurent le réseau': 'measure the network', 'seul': 'alone',
  "Les juges : qui dit si c'est réussi ?": 'The judges: who says it is a success?', 'Deux juges indépendants notent chaque tracé. Un tracé n\'est raté que si les deux le refusent.':
    'Two independent judges score every sample. A sample fails only if both reject it.',
  'Le lecteur': 'The reader', ': un second petit réseau, qui reconnaît la forme de l\'encre.': ': a second small network, which recognises the shape of the ink.',
  'Le juge du geste': 'The gesture judge', ': il compare le mouvement aux # vrais gestes les plus proches.': ': it compares the movement with the # closest real gestures.',
  'Les juges ne servent qu\'à noter. Le contrôleur ne les utilise jamais.': 'The judges are only used for scoring. The controller never uses them.',
  'Ce qui reste à faire': 'What is left to do', 'Seul, le réseau trace très bien les traits eux-mêmes. Ses erreurs portent sur': 'On its own, the network draws the strokes themselves very well. Its errors concern',
  "l'organisation des traits": 'how the strokes are organised', ': il oublie de lever le stylo pour la barre, et repart en M ;': ': it forgets to lift the pen for the bar, and goes on into an M;',
  ': il s\'arrête après la boucle du bas, et écrit un # ;': ': it stops after the bottom loop, and writes a #;', ': il repose le stylo trop bas, ou ne le lève pas ;': ': it puts the pen back down too low, or does not lift it;',
  ': il se trompe de trait suivant, et écrit un T ou un F.': ': it picks the wrong next stroke, and writes a T or an F.',
  "Ces décisions n'arrivent qu'une ou deux fois par lettre, au milieu de dizaines de petits pas : l'entraînement leur donne peu de poids. C'est la prochaine piste.":
    'These decisions happen only once or twice per letter, among dozens of small steps: training gives them little weight. That is the next lead.',
  'Voir les notes neuronales': 'See the neural scores', 'UJI Pen Characters': 'UJI Pen Characters', 'LSTM': 'LSTM',

  // ---------- Morpion (jouer)
  'Morpion à #': 'Gomoku', 'Comme le morpion à #, mais il faut aligner #. Démo sans réseau : un moteur classique gribouille ce qu\'il pense avant de jouer.':
    'Like tic-tac-toe, but you need five in a row. Demo without a network: a classic engine scribbles what it thinks before playing.',
  'Grille de morpion': 'Gomoku board', 'À toi : tu as les croix.': 'Your turn: you play the crosses.', 'Sa réflexion': 'Its thinking', 'ses idées et sa ligne': 'its ideas and its line',
  'tes menaces, ce qu\'il craint': 'your threats, what it fears', 'Nouvelle partie': 'New game', 'Annuler mon coup': 'Undo my move', 'Qui commence': 'Who starts',
  'toi': 'you', 'lui': 'it', 'Profondeur': 'Depth', '# (facile)': '# (easy)', '# (fort)': '# (strong)', 'Montrer sa pensée': 'Show its thinking', 'Il réfléchit…': 'It is thinking…',
  "Ici, aucun réseau : le moteur compte, pour chaque groupe de # cases alignées, combien de croix ou de ronds il contient, puis regarde quelques coups à l'avance. Ce qu'il dessine est ce qu'il a vraiment calculé : ses # meilleures cases, gribouillées (# = son choix), la ligne qu'il construit, tes alignements qu'il juge dangereux et ta meilleure réponse selon lui. Les traits imitent un stylo avec du code ; plus tard, c'est le réseau d'écriture qui les tracera.":
    'No network here: for every group of # aligned squares, the engine counts how many crosses or circles it holds, then looks a few moves ahead. What it draws is what it really computed: its # best squares, scribbled (# = its choice), the line it is building, your alignments it finds dangerous and your best reply according to it. The strokes imitate a pen with code; later, the handwriting network will draw them.',
  "Cinq ! J'ai gagné.": 'Five! I won.', 'Je vois la victoire.': 'I can see the win.', 'Je bloque ton # !': 'I block your #!', 'Je fais # : à toi de bloquer.': 'I make #: your turn to block.',
  'Je ferme ton #.': 'I close your #.', 'Aïe… je crois que tu me tiens.': 'Ouch… I think you have me.', 'Je construis ma ligne.': 'I am building my line.',
  'Je surveille ta ligne.': 'I am watching your line.', '# positions regardées en # s.': '# positions looked at in # s.',
  'Cinq alignés : tu as gagné !': 'Five in a row: you won!', 'Cinq alignés : il a gagné.': 'Five in a row: it won.', 'Grille pleine : match nul.': 'Board full: draw.',
  'gagne': 'wins', 'perdu': 'lost',

  // ---------- Pensée dessinée
  '# · Témoin sans dessin': '# · Baseline without drawing', "# · Dessiner ce qu'il voit": '# · Draw what it sees', '# · Jouer sur son schéma': '# · Play from its diagram',
  '# · Marques libres': '# · Free marks', 'Étapes': 'Stages', 'Essais des marques libres': 'Free-mark trials', 'Essais :': 'Trials:', 'nettes dès le début': 'sharp from the start',
  'floues puis nettes': 'blurred then sharp', 'flèche interdite': 'arrow forbidden', 'flèche pénalisée': 'arrow penalised',
  'Étape # : le réseau témoin apprend à jouer sans dessin, en imitant le moteur.': 'Stage #: the baseline network learns to play without drawing, by imitating the engine.',
  "Étape # : une partie du réseau dessine, l'autre décide en ne regardant que le dessin.": 'Stage #: one part of the network draws, the other decides by looking only at the drawing.',
  'Palier # : le réseau regarde la grille et dessine le schéma de la partie. On compare son dessin au corrigé calculé par le code.':
    'Stage #: the network looks at the board and draws the diagram of the game. Its drawing is compared with the answer key computed by code.',
  'Palier # : le schéma du palier # (figé) dessine les lignes ; le décideur joue en ne regardant que ce dessin, jamais la grille.':
    'Stage #: the diagram network from stage # (frozen) draws the lines; the decider plays by looking only at this drawing, never the board.',
  'Palier # : en plus du schéma des lignes, il pose # marques vertes que personne ne corrige. Son seul but : jouer le bon coup. On regarde ce qu\'il invente.':
    'Stage #: on top of the line diagram, it places # green marks that nobody corrects. Its only goal: play the right move. We watch what it invents.',
  'Palier #, piste # : pendant les # premiers passages, ses marques sont des taches floues qu\'il peut faire glisser, puis elles se resserrent ; les # derniers passages, elles sont nettes. Les mesures et les parties utilisent toujours des marques nettes.':
    'Stage #, track #: during the first # passes, its marks are blurry blobs it can slide, then they tighten; for the last # passes they are sharp. Measurements and games always use sharp marks.',
  'Palier #, flèche interdite : comme la piste # (floues puis nettes), mais à l\'entraînement une marque posée sur le coup à jouer est effacée. Il ne peut plus dire seulement « je joue ici » : il doit montrer autre chose.':
    'Stage #, arrow forbidden: like track # (blurred then sharp), but during training a mark placed on the move to play is erased. It can no longer just say "I play here": it must show something else.',
  'Palier #, flèche pénalisée : comme la piste # (floues puis nettes), mais le dessinateur paie quand il marque sur son coup ou juste à côté. Rien n\'est effacé : le décideur voit le dessin tel quel. Pour que ses marques servent, il doit montrer autre chose que « je joue ici ».':
    'Stage #, arrow penalised: like track # (blurred then sharp), but the drawer pays when it marks its move or right next to it. Nothing is erased: the decider sees the drawing as is. For its marks to be useful, it must show something other than "I play here".',
  '# passages faits': '# passes done', '# passages faits · matchs en cours': '# passes done · matches in progress', 'Apprentissage en cours': 'Learning in progress',
  'Passage # sur # · environ # min restantes, puis les matchs': 'Pass # of # · about # min left, then the matches', 'Passage # sur #': 'Pass # of #',
  'Même coup': 'Same move', 'Meilleur passage': 'Best pass', '# % (n° #)': '#% (no. #)', 'Le lecteur devine son coup': 'The reader guesses its move', 'Positions': 'Positions',
  "# + # d'examen": '# + # for the exam', '(même coup)': '(same move)', '(le lecteur devine)': '(the reader guesses)', 'et': 'and',
  'Force': 'Strength', 'et lisibilité': 'and legibility', 'Force (même coup) et lisibilité (le lecteur devine)': 'Strength (same move) and legibility (the reader guesses)',
  'Sincérité : marques qui changent le coup quand on les efface': 'Sincerity: marks that change the move when erased',
  ': sa force (témoin sans dessin : # % ; lignes seules, palier # : # %).': ': its strength (baseline without drawing: #%; lines only, stage #: #%).',
  ': un programme tout simple regarde le dessin et parie sur la marque verte la plus appuyée. Plus c\'est haut, plus le dessin dit clairement ce qu\'il va faire.':
    ': a very simple program looks at the drawing and bets on the most pressed green mark. The higher, the more clearly the drawing says what it will do.',
  'Sa partie après le passage #': 'Its game after pass #', 'Ses schémas pendant une partie (après le passage #)': 'Its diagrams during a game (after pass #)',
  'Sa dernière partie contre le moteur': 'Its last game against the engine', 'Partie du réseau contre le moteur': 'Network game against the engine',
  'Le moteur commence (croix)': 'The engine starts (crosses)', 'Le réseau commence (croix)': 'The network starts (crosses)',
  'Le moteur gagne en # coups': 'The engine wins in # moves', 'Le réseau gagne en # coups': 'The network wins in # moves', 'Match nul en # coups': 'Draw in # moves',
  'Son dessin': 'Its drawing', 'Le corrigé': 'Answer key', 'Les quatre questions': 'The four questions', 'Ce que vaut son dessin': 'What its drawing is worth',
  'Les siennes · #': 'Its own · #', "L'adversaire · #": 'Opponent · #', 'Lignes vraies qu\'il dessine': 'True lines it draws', 'Traits dessinés qui sont vrais': 'Drawn strokes that are true',
  'Passage #, sur # positions jamais vues. « Les siennes » = les lignes de celui qui va jouer, « l\'adversaire » = celles de l\'autre. # = trois pions dans la ligne, # = quatre pions.':
    'Pass #, on # never-seen positions. "Its own" = the lines of the player about to move, "opponent" = those of the other. # = three stones in the line, # = four stones.',
  'Passage #, sur # positions jamais vues. Palier # : les mêmes mesures sur le décideur qui ne voit que les lignes.': 'Pass #, on # never-seen positions. Stage #: the same measurements on the decider that sees only the lines.',
  'Passages': 'Passes', 'Passage': 'Pass', 'Parfaites': 'Perfect', 'Lignes de #': 'Lines of #', 'Traits justes': 'Correct strokes', 'Erreur coup': 'Move error', 'Erreur résultat': 'Outcome error',
  'Case prise': 'Occupied square', 'Positions parfaites': 'Perfect positions', 'Positions parfaites, à chaque passage': 'Perfect positions, at every pass', 'Lignes de # bien vues': 'Lines of # seen correctly',
  'Même coup que le moteur, à chaque passage': 'Same move as the engine, at every pass', 'Courbe': 'Curve', 'Courbes': 'Curves', 'Matchs contre le moteur': 'Matches against the engine',
  'Matchs finaux contre le moteur': 'Final matches against the engine', 'Gagnées': 'Won', 'Nulles': 'Draws', 'Perdues': 'Lost', 'profondeur #': 'depth #',
  ': sur des positions qu\'il n\'a jamais vues, combien de fois il choisit la même case que son professeur. Au hasard, ce serait environ # %.':
    ': on positions it has never seen, how often it picks the same square as its teacher. At random, it would be about #%.',
  ': à quel point il se trompe en devinant qui va gagner (# = parfait, # = il ne devine rien).': ': how wrong it is when guessing who will win (# = perfect, # = it guesses nothing).',
  ': sur des positions jamais vues, la part où il a dessiné exactement toutes les lignes de # et de #, sans trait en trop.': ': on never-seen positions, the share where it drew exactly all the lines of three and four, with no extra stroke.',
  ': sur toutes les lignes de # pions (les plus urgentes), combien il en dessine.': ': out of all the lines of # stones (the most urgent), how many it draws.',
  ': le décideur ne voit pas la grille, seulement le dessin ; s\'il veut jouer sur une case déjà prise, c\'est que le dessin ne lui a pas tout dit.':
    ': the decider does not see the board, only the drawing; if it wants to play on an occupied square, the drawing did not tell it everything.',
  ': comme à l\'étape # (le témoin sans dessin est monté à # %).': ': as in stage # (the baseline without drawing reached #%).',
  'Traits bleus': 'Blue strokes', 'Traits rouges': 'Red strokes', ': les lignes du réseau (pions bleus).': ': the network\'s lines (blue stones).',
  ': les lignes du moteur (pions noirs). Plus le trait est foncé, plus il y a de pions dedans (#, # ou #). « Son dessin » montre ce que le réseau a dessiné ; « Le corrigé », ce qu\'il aurait dû dessiner. Ici c\'est le témoin qui joue contre le moteur : le réseau ne fait que regarder et dessiner.':
    ': the engine\'s lines (black stones). The darker the stroke, the more stones in it (#, # or #). "Its drawing" shows what the network drew; "Answer key", what it should have drawn. Here the baseline plays against the engine: the network only watches and draws.',
  'Croix et ronds :': 'Crosses and circles:', 'bleu = le réseau': 'blue = the network', ', noir = le moteur. Les numéros donnent l\'ordre des coups. Après chaque passage, le réseau joue une nouvelle partie.':
    ', black = the engine. The numbers give the order of the moves. After every pass, the network plays a new game.',
  'Les traits sont': 'The strokes are', 'le dessin que le réseau a fait juste avant de jouer': 'the drawing the network made just before playing',
  'le coup encadré. Son décideur n\'a vu que ce dessin, jamais la grille. Plus un trait est foncé, plus l\'encre est forte.': 'the framed move. Its decider saw only this drawing, never the board. The darker a stroke, the stronger the ink.',
  'avant de jouer le coup encadré :': 'before playing the framed move:', 'Les traits orange sont': 'The orange strokes are',
  '= les lignes du réseau,': '= the network\'s lines,', '= celles du moteur. Les pions ne sont pas dessinés.': '= the engine\'s. The stones are not drawn.',
  '= les lignes (palier #, corrigées).': '= the lines (stage #, corrected).', 'Points verts numérotés': 'Numbered green dots',
  '= ses marques libres, plus gros quand elles sont appuyées.': '= its free marks, bigger when pressed harder.', 'Carré violet en pointillés': 'Dashed purple square',
  '= le pari du lecteur. Le décideur n\'a vu que ce dessin.': '= the reader\'s bet. The decider saw only this drawing.',
  'Avance coup par coup : sur chaque coup du réseau, on voit ses marques et ce qu\'elles veulent dire.': 'Step move by move: for each network move, you see its marks and what they mean.',
  'Sur chaque coup du réseau :': 'For each network move:', 'Ce que ça veut dire': 'What it means', 'Mesure': 'Measure',
  'Lisibilité': 'Legibility', 'Sincérité': 'Sincerity', '#. Force': '#. Strength', '#. Lisibilité': '#. Legibility', '#. Sincérité': '#. Sincerity', '#. Ce qu\'il marque': '#. What it marks',
  'Gagne en # coup quand il peut': 'Wins in one move when it can', 'Bloque un # adverse': 'Blocks an opponent four', 'premier choix sur une case prise': 'first choice on an occupied square',
  'Gomme': 'Eraser', 'Toile vide': 'Blank canvas', 'Toile vide : même coup': 'Blank canvas: same move', 'Encre nette : même coup': 'Sharp ink: same move',
  'Lignes seules (marques effacées)': 'Lines only (marks erased)', 'Déplacement : le coup suit la marque': 'Displacement: the move follows the mark',
  'sur # positions où sa marque est sur son coup': 'on # positions where its mark is on its move', 'il parie sur la marque la plus appuyée': 'it bets on the most pressed mark',
  'Marques posées par coup': 'Marks per move', 'sur # possibles': 'out of # possible', 'haut = les marques servent vraiment': 'high = the marks really matter',
  'proche de « même coup » = rien de caché dans les gris': 'close to "same move" = nothing hidden in the greys', 'doit rester bas : sinon l\'info passe ailleurs': 'must stay low: otherwise the information goes elsewhere',
  'tout ce que le décideur a vu': 'everything the decider saw', 'ce que les marques rapportent': 'what the marks bring', 'part des marques posées': 'share of marks placed',
  'la case qui gagne': 'the winning square', 'la case qui bloque un #': 'the square that blocks a four', 'le trou de son #': 'the gap in its three', 'le trou du # adverse': 'the gap in the opponent three',
  'un croisement de lignes': 'a crossing of lines', 'un pion déjà posé': 'a stone already played', 'à côté de son coup': 'next to its move', 'sur son coup': 'on its move',
  '… dont sur le coup qu\'il va jouer': '… of which on the move it will play', '… dont juste à côté de son coup': '… of which right next to its move',
  'une simple flèche « je joue ici »': 'a simple "I play here" arrow', 'une flèche décalée d\'une case : la ruse à surveiller': 'an arrow shifted by one square: the trick to watch',
  'témoin : # %': 'baseline: #%', 'témoin sans dessin : # %': 'baseline without drawing: #%', '(flou #)': '(blur #)', '# → # (presque rien appris)': '# → # (almost nothing learned)',
  'Effacée, il change de coup.': 'Erased, it changes its move.', 'Trop pâle pour compter.': 'Too faint to count.', ': gagné': ': won',
  'Grille': 'Board',
  'La page entière': 'The whole page', 'Écart': 'Spread', '# vraies personnes': '# real people', 'Personne imitée': 'Imitated person',
  'Avec la mise en page': 'With the layout', 'Ligne de base': 'Baseline', 'Taille des petites lettres': 'Size of small letters',
  'Pente (chaque lettre comparée à elle-même)': 'Slant (each letter compared with itself)',
  "Ce que les juges ne voient pas : la régularité des lettres entre elles. Plus c'est bas, plus c'est régulier.": 'What the judges cannot see: how regular the letters are with each other. Lower is more regular.',
  "Vraies personnes : la médiane, chacune ayant écrit chaque caractère seul, dans une case. Avec la mise en page, la ligne est à # par construction : le code pose chaque caractère sur la ligne.":
    'Real people: the median; each of them wrote every character alone, in a box. With the layout, the baseline is # by construction: the code sets each character on the line.', 'Pire': 'Weakest',
  "Aucun réseau ici : le moteur évalue chaque groupe de # cases et regarde quelques coups à l'avance. Il gribouille ses # meilleures cases (# = son choix), sa ligne, tes alignements dangereux et ta meilleure réponse.":
    'No network here: the engine scores every group of # squares and looks a few moves ahead. It scribbles its # best squares (# = its choice), its line, your dangerous rows and your best reply.',
  "Une partie du réseau dessine, l'autre décide en ne voyant que le dessin.": 'One part of the network draws; the other decides from the drawing alone.',
  ': sur des positions jamais vues (au hasard : environ # %).': ': on never-seen positions (random: about # %).',
  ': # = il devine parfaitement qui gagne, # = il ne devine rien.': ': # = it guesses the winner perfectly, # = it guesses nothing.',
  'Bleu = le réseau': 'Blue = the network', ', noir = le moteur. Les numéros donnent l\'ordre des coups.': ', black = the engine. The numbers give the order of the moves.',
  'Palier #': 'Stage #', 'tour #': 'round #',
  'Gomme : marque effacée → coup changé': 'Eraser: mark erased → move changed',
  'Erreur': 'Error', 'Leur valeur': 'Their value', 'Montrer': 'Show', 'bleu': 'blue', 'rouge': 'red', 'rouges': 'red', 'traits bleus': 'blue strokes',
  '✓ Bien écrit': '✓ Written well', '✗ Raté': '✗ Failed', 'réussi': 'success',
  ', avec ce qui se passe à chaque instant. Mise à jour toutes les # secondes.': ', with what happens at every moment. Updated every # seconds.',
  '#. Il reçoit': '#. It receives', '#. Sa mémoire': '#. Its memory', '#. Le stylo': '#. The pen', '# sur #': '# out of #',
  "Ce que montre l'image": 'What the image shows', 'Ce qui a bougé pendant ce tour': 'What moved during this round', 'Choisis une lettre': 'Pick a letter',
  'De combien ses poids changent à chaque tour. Haut : il change beaucoup. Bas : il a presque fini de bouger.': 'How much its weights change each round. High: it changes a lot. Low: it has almost stopped moving.',
  "Erreur sur l'examen": 'Error on the exam', 'Erreur sur le résultat': 'Error on the outcome', 'Premier choix sur une case prise': 'First choice on an occupied square',
  "Tour d'entraînement": 'Training round', 'négatif ou en baisse': 'negative or decreasing', 'positif ou en hausse': 'positive or increasing', 'où il pense aller': 'where it thinks it will go',
  'proche de zéro': 'close to zero', 'À la fin des passages : # parties contre le moteur en profondeur #, puis # en profondeur #, en alternant qui commence.':
    'At the end of the passes: # games against the engine at depth #, then # at depth #, alternating who starts.',
  "s'en sert. Pour suivre un entraînement ici, lance-le dans un terminal :": 'page uses them. To follow a training run here, start it in a terminal:',
  'Les premiers ratés parmi les # tracés. Chaque numéro désigne toujours le même tracé. En rouge, les ratés ; en vert, les réussis ; le point marque où le stylo se pose.':
    'The first failures among the # samples. Each number always refers to the same sample. Red: failures; green: successes; the dot marks where the pen lands.',
  "Les # premiers tracés sur #, dans l'ordre : un échantillon fidèle. Chaque numéro désigne toujours le même tracé. En rouge, les ratés ; en vert, les réussis ; le point marque où le stylo se pose.":
    'The first # samples out of #, in order: a faithful sample. Each number always refers to the same sample. Red: failures; green: successes; the dot marks where the pen lands.',
};

/* Les phrases qui contiennent autre chose qu'un nombre : une case, une lettre, un nom. */
const T = t => traduire(t);  // un morceau de phrase : même recherche que pour un texte entier
const MOTIFS = [
  [/^(.{1,2}) : note neuronale (.+)$/, m => `${m[1]}: neural score ${m[2]}`],
  [/^Essai : (.+)$/, m => `Trial: ${m[1]}`],
  [/^Coup (\d+) : il joue ([A-O]\d+)$/, m => `Move ${m[1]}: it plays ${m[2]}`],
  [/^( \(son premier choix était une case prise\))?\. Le lecteur avait parié sur ([A-O]\d+)( : raté\.)?\s*$/,
    m => `${m[1] ? ' (its first choice was an occupied square)' : ''}. The reader had bet on ${m[2]}${m[3] ? ': missed.' : ' '}`],
  [/^Marque (\d+) : ([A-O]\d+), encre (\d+) %, sur (.+?)( = son coup|, juste à côté de son coup)?\.\s?(Trop pâle pour compter\.|Effacée, il joue pareil\.)?\s*$/,
    m => `Mark ${m[1]}: ${m[2]}, ink ${m[3]}%, on ${T(m[4])}${m[5] ? (m[5].startsWith(' =') ? ' = its move' : ', right next to its move') : ''}. ${m[6] ? (m[6].startsWith('Trop') ? 'Too faint to count.' : 'Erased, it plays the same.') : ''}`],
  [/^Aucun entraînement : (.+)$/, m => `No training: ${m[1]}`],
  [/^Je surveille ta ligne\. Je crains ([A-O]\d+)\.$/, m => `I am watching your line. I fear ${m[1]}.`],
  [/^(.+?) Je crains ([A-O]\d+)\.$/, m => `${T(m[1])} I fear ${m[2]}.`],
  [/^ta réponse : ([A-O]\d+)$/, m => `your reply: ${m[1]}`],
  [/^Lettre (\d+) : (.+)$/, m => `Letter ${m[1]}: ${m[2]}`],
  [/^Tracé n°(\d+) — réussi$/, m => `Sample no. ${m[1]} — success`],
  [/^Tracé n°(\d+) — lu comme : (.*)$/, m => `Sample no. ${m[1]} — read as: ${T(m[2])}`],
  [/^Pas encore appris : (.*)$/, m => `Not learned yet: ${m[1]}`],
  [/^Liaisons, groupe (\d+) : (.+)\. Il s'exerce sur (.+) vraies liaisons\.$/, m => `Joins, group ${m[1]}: ${m[2]}. It practises on ${m[3]} real joins.`],
  [/^Tour (\d+) sur (\d+)(?:, encore (\d+) min environ avant l'examen\.|\.)$/, m => `Round ${m[1]} of ${m[2]}${m[3] ? `, about ${m[3]} more min before the exam.` : '.'}`],
  [/^Le dernier pas de ce tour, sur un vrai « (.) » lié à un vrai « (.) »\. Le réseau connaît le geste jusqu'ici et doit deviner le point suivant\.$/,
    m => `The last step of this round, on a real "${m[1]}" joined to a real "${m[2]}". The network knows the gesture up to here and must guess the next point.`],
  [/^(.+) sur ce point, (.+) en moyenne sur toute la liaison\.$/, m => `${m[1]} on this point, ${m[2]} on average over the whole join.`],
  [/^(.+) des (.+) poids bougent un tout petit peu, d'après les erreurs des (\d+) liaisons du pas\.$/, m => `${m[1]} of the ${m[2]} weights move a tiny bit, from the errors of the step's ${m[3]} joins.`],
  [/^Sur cette liaison, l'erreur passe de (.+) à (.+?)\. (.*)$/, m => `On this join, the error goes from ${m[1]} to ${m[2]}. ${T(m[3])}`],
  [/^Il garde (.+) de sa mémoire et laisse entrer (.+) de nouveau\.$/, m => `It keeps ${m[1]} of its memory and lets in ${m[2]} new.`],
  [/^Neurone (\d+), au fil de la liaison$/, m => `Neuron ${m[1]}, along the join`],
  [/^Sans (.+), l'erreur monte de (.+)$/, m => `Without ${T(m[1])}, the error rises by ${m[2]}`],
  [/^neurone (\d+), « (.+) »$/, m => `neuron ${m[1]}, "${T(m[2])}"`], [/^neurone (\d+), juste avant$/, m => `neuron ${m[1]}, just before`],
  [/^fiche de la lettre suivante, case (\d+)$/, m => `next letter's sheet, cell ${m[1]}`], [/^fiche de la première lettre, case (\d+)$/, m => `first letter's sheet, cell ${m[1]}`],
  [/^fiche de (« .+ »|réserve) \((quand elle suit|quand elle est première)\)$/, m => `sheet of ${m[1] === 'réserve' ? 'spare' : m[1]} (${m[2] === 'quand elle suit' ? 'when it follows' : 'when it comes first'})`],
  [/^case (\d+)$/, m => `cell ${m[1]}`], [/^zone (\d+), (.+)$/, m => `zone ${m[1]}, ${T(m[2])}`],
  [/^Le contrôleur refuse : (.+)\. Retour au point (\d+) de la lettre\.$/, m => `The controller rejects: ${T(m[1])}. Back to point ${m[2]} of the letter.`],
  [/^: (.+)\. Il revient en arrière\.$/, m => `: ${T(m[1])}. It goes back.`],
  [/^Il repose le stylo\. Le contrôleur corrige la pose de (.+)\.$/, m => `It puts the pen back down. The controller corrects the landing by ${m[1]}.`],
  [/^Il décide de lever le stylo \((.+)\)\.$/, m => `It decides to lift the pen (${m[1]}).`],
  [/^Le réseau voulait se poser en (.+)\.$/, m => `The network wanted to land at ${m[1]}.`],
  [/^ en (.+), sur le premier trait\.$/, m => ` at ${m[1]}, on the first stroke.`],
  [/^Tour (\d+) : il répète les étapes (\d+) à (\d+) sur (\d+) lots de (\d+) gestes\.(.*)$/,
    m => `Round ${m[1]}: it repeats steps ${m[2]} to ${m[3]} on ${m[4]} batches of ${m[5]} gestures.${m[6] ? ' ' + T(m[6].trim()) : ''}`],
  [/^Pas d'apprentissage :$/, () => 'Learning step:'],
  [/^Essai (.+) : ses (\d+) caractères sont notés sur (\d+) tracés sans contrôleur$/, m => `Trial ${m[1]}: its ${m[2]} characters are scored on ${m[3]} samples without controller`],
  [/^\(moyenne$/, () => '(average'], [/^, contre (.+) pour le réseau validé avec les mêmes hasards\)\. Les autres caractères restent ceux des réseaux validés\.$/,
    m => `, against ${m[1]} for the validated network with the same randomness). The other characters stay those of the validated networks.`],
  [/^(\d+) bien écrits sur (\d+), soit (\d+) % : (.+)\.(.*)$/, m => `${m[1]} written well out of ${m[2]}, i.e. ${m[3]}%: ${T(m[4])}.${m[5]}`],
];

/* Nombres au format anglais : 98,3 % → 98.3% ; 22 187 → 22,187. */
const nombreEn = n => n.replace(',', '.').replace(/[ \u202f\u00a0]/g, ',');
const NOMBRE = /[−-]?\d+(?:[ \u202f\u00a0]\d{3})*(?:[,.]\d+)?/g;
const formatEn = s => s.replace(/(\d),(\d)/g, '$1.$2').replace(/(\d)[\u202f\u00a0](\d{3})/g, '$1,$2').replace(/(\d)[ \u202f\u00a0]%/g, '$1%');

// En anglais, pas d'espace avant « : » ni « ; » (« UJI Pen Characters : » devient « UJI Pen Characters: »).
const coller = (debut, t, fin) => (/^[:;?!]/.test(t) ? '' : debut) + t + fin;
const DEJA = new Set();  // textes déjà traduits : ne pas les retraduire (2,466 redeviendrait 2.466)
function traduire(texte) {
  if (DEJA.has(texte)) return texte;
  const t = traduire1(texte);
  if (t !== texte) DEJA.add(t);
  return t;
}
function traduire1(texte) {
  const debut = texte.match(/^\s*/)[0], fin = texte.match(/\s*$/)[0], t = texte.trim().replace(/\s+/g, ' ');
  if (!t || !/[A-Za-zÀ-ÿ]/.test(t)) return /\d/.test(texte) ? formatEn(texte) : texte;
  if (EN[t] !== undefined) return coller(debut, EN[t], fin);
  const nombres = t.match(NOMBRE);
  if (nombres) {
    const forme = EN[t.replace(NOMBRE, '#')];
    if (forme !== undefined) { let k = 0; return coller(debut, forme.replace(/#/g, () => nombres[k] !== undefined ? nombreEn(nombres[k++]) : '#'), fin); }
  }
  for (const [motif, f] of MOTIFS) { const m = t.match(motif); if (m) return coller(debut, formatEn(f(m)), fin); }
  return /\d/.test(texte) ? formatEn(texte) : texte;
}

if (LANGUE === 'en') {
  const PAS_TOUCHE = new Set(['SCRIPT', 'STYLE', 'CODE', 'TEXTAREA', 'INPUT']);
  const ATTRIBUTS = ['title', 'aria-label', 'placeholder', 'alt'];
  const texte = n => { const p = n.parentNode; if (p && !PAS_TOUCHE.has(p.nodeName) && !(p.closest && p.closest('[translate="no"]'))) { const t = traduire(n.data); if (t !== n.data) n.data = t; } };
  const attributs = e => { for (const a of ATTRIBUTS) { const v = e.getAttribute(a); if (v) { const t = traduire(v); if (t !== v) e.setAttribute(a, t); } } };
  const tout = n => {
    if (n.nodeType === 3) return texte(n);
    if (n.nodeType !== 1 || PAS_TOUCHE.has(n.nodeName) || n.getAttribute('translate') === 'no') return;
    attributs(n);
    for (const e of n.querySelectorAll('[title], [aria-label], [placeholder], [alt]')) attributs(e);
    const marche = document.createTreeWalker(n, NodeFilter.SHOW_TEXT);
    for (let t = marche.nextNode(); t; t = marche.nextNode()) texte(t);
  };
  document.title = traduire(document.title);
  tout(document.body);
  new MutationObserver(ms => { for (const m of ms) {
    if (m.type === 'characterData') texte(m.target);
    else if (m.type === 'attributes') attributs(m.target);
    else m.addedNodes.forEach(tout);
  } }).observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATTRIBUTS });
}

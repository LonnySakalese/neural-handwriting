# Dessin émergent, dérive du langage et modèles de traits appris comme canal d'explication

(Recherche faite le 2026-12-26. Les sources viennent de recherches web et de pages arXiv, ACL ou CVPR lues dans cette session. Graves 2013 est cité de mémoire et son URL n'a pas été rouverte dans cette session.)

## 1. Communication graphique émergente : les dessins s'éloignent-ils de la lisibilité humaine, et comment l'a-t-on préservée ?

### Takeaway
Oui. Sans contrainte, des agents qui communiquent par dessin inventent un protocole efficace entre eux mais illisible pour les humains. Les humains n'y font pas mieux que le hasard. La lisibilité revient grâce à des biais inductifs : une perte perceptuelle (VGG) qui rapproche le dessin de la photo, des encodeurs pré-entraînés (VGG, CLIP), ou un générateur de croquis pré-entraîné et gelé. Les dessins utilisés sont des lignes droites, des pixels ou des primitives. Je n'ai trouvé aucun travail où le canal est un modèle de traits appris sur de l'écriture humaine (style LSTM avec mixture density network, MDN).

### Cited Findings
- Mihai et Hare, « Learning to Draw: Emergent Communication through Sketching », arXiv 2106.02067 (v1 du 3 juin 2021, v2 du 9 nov. 2021), oral à NeurIPS 2021. Un émetteur dessine, le receveur choisit l'image cible. La procédure de dessin est différentiable et l'entraînement se fait de bout en bout — [arXiv](https://arxiv.org/abs/2106.02067v2) ; [NeurIPS](https://neurips.cc/virtual/2021/oral/28082) ; [OpenReview](https://openreview.net/forum?id=YIyYkoJX2eA)
  - Le canal se compose de 20 lignes droites noires d'épaisseur constante. Leurs coordonnées sont produites par un MLP placé sur VGG16 gelé, puis passent par un rastériseur différentiable. Des variantes vont de 5 à 50 lignes ou utilisent des nuages de points — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.02067)
  - La perte perceptuelle est la différence au carré entre les features VGG16 normalisées du croquis et celles de la photo, sur 5 couches (relu1_2 à relu5_3). Elle s'ajoute à la perte du jeu — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.02067)
  - Étude humaine pilote sur STL-10 : 9 distracteurs, 6 participants, 150 parties chacun, hasard à 10 %. Avec la perte du jeu seule, les agents entre eux réussissent 100 % mais les humains seulement 8,3 % (±5,4). Avec la perte perceptuelle ajoutée, les agents réussissent 93,3 % et les humains 38,3 % (±2,5). La classe est reconnue dans 55,6 % des cas. Le gain est statistiquement significatif — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.02067)
  - Sans perte perceptuelle, les agents communiquent bien entre eux (environ 72 % dans le jeu original, 83 à 95 % dans les jeux « orientés objet »), mais leurs croquis ne ressemblent pas aux photos et le protocole n'est pas interprétable par un humain. C'est la dérive graphique — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.02067)
  - Le choix de l'objectif du jeu oriente le protocole vers des formes plus pictographiques ou plus symboliques. Un agent entraîné avec la perte perceptuelle peut jouer avec un humain — [arXiv](https://arxiv.org/abs/2106.02067v2)
- « Sketching with CLIP » (SVRHM 2021, arXiv 2110.08203) remplace VGG16 par le ViT de CLIP. L'article montre que les pertes de représentation changent les dessins produits et pose la question de ce qui rend interprétable un canal visuel contraint — [PDF Southampton](https://eprints.soton.ac.uk/454320/1/SVRHM_2021_Sketching_with_CLIP_1_.pdf) ; [arXiv](https://arxiv.org/pdf/2110.08203v2)
- Qiu et al., « Emergent Graphical Conventions in a Visual Communication Game », arXiv 2111.14210 (nov. 2021), NeurIPS 2022. L'émetteur dessine sur un canevas et les deux agents co-évoluent par apprentissage par renforcement. Les conventions sont mesurées selon trois axes : iconicité, symbolicité et sémanticité. La décision précoce, l'adaptation mutuelle et la décision séquentielle favorisent la symbolicité tout en préservant l'iconicité. Les agents passent d'un mode conventionnel à un mode iconique selon leur familiarité avec le référent. Les auteurs reconnaissent une limite de leurs émetteurs pré-entraînés en deux étapes (photo, puis croquis pixel) — [arXiv](https://arxiv.org/abs/2111.14210v4) ; [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/550ff553efc2c58410f277c667d12786-Abstract.html)
- Lei et al., « Emergent Communication in Interactive Sketch Question Answering », NeurIPS 2023 (arXiv 2310.15597). La communication se fait en plusieurs tours, l'émetteur ajoutant des pixels au croquis. Il utilise un générateur de croquis pré-entraîné et gelé (un GAN), pas des traits. L'objectif affiché est la lisibilité humaine. Un travail multi-tour antérieur n'avait qu'un retour binaire basé sur la distance CLIP — [arXiv](https://arxiv.org/html/2310.15597v1) ; [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/746cf1bc2337700f7f0c35c7b02638cc-Paper-Conference.pdf)
- Une recherche de travaux 2024 et 2025 sur la communication émergente par dessin n'a renvoyé que les travaux de 2021 à 2023 cités plus haut — [résultats de recherche ; voir les URL ci-dessus]

### Inferences
- Le résultat de Mihai et Hare (8,3 % contre 38,3 %) sert directement de référence pour le projet. On y voit que l'optimisation pour la tâche détruit la lisibilité, et qu'un a priori « humain » la restaure en partie seulement (38 %, loin de 100 %).
- Dans tous ces travaux, l'a priori de lisibilité est perceptuel (VGG ou CLIP comparé à une photo) ou passe par un générateur gelé de type GAN. Utiliser un modèle de stylo appris sur de l'écriture humaine (LSTM avec MDN) comme seul canal est un a priori de nature différente, qui porte sur la dynamique du geste et non sur l'apparence finale. Je n'ai pas trouvé de précédent.

### Gaps
- Je n'ai pas trouvé de chiffres de lisibilité humaine dans Qiu et al. (je n'ai lu que le résumé et des extraits).
- Je n'ai trouvé aucun jeu de type Pictionary entre agents avec un modèle de traits séquentiel publié après 2023. L'absence n'est pas prouvée : la recherche n'a porté que sur les résumés.

## 2. Dérive du langage dans la communication émergente ou affinée, et remèdes

### Takeaway
Quand on affine des agents pré-entraînés sur une récompense de tâche, leur langage dérive. La dérive est syntaxique, sémantique ou pragmatique. Les remèdes publiés sont la vraisemblance sous un modèle de langue (contrainte syntaxique), l'ancrage visuel (contrainte sémantique) et le reranking des échantillons d'un modèle de langue par la récompense multi-agents. Ce sont les analogues textuels de la perte perceptuelle utilisée pour les dessins.

### Cited Findings
- Lee, Cho et Kiela, « Countering Language Drift via Visual Grounding », EMNLP-IJCNLP 2019, p. 4385-4395, arXiv 1909.04499. La traduction automatique y devient un jeu de communication entre agents pré-entraînés, sur Multi30k. La combinaison d'une contrainte syntaxique (vraisemblance sous un modèle de langue) et d'une contrainte sémantique (ancrage visuel) donne la meilleure communication tout en gardant une syntaxe et un sens anglais — [ACL Anthology](https://aclanthology.org/D19-1447/) ; [arXiv](https://web3.arxiv.org/abs/1909.04499)
- Lazaridou, Potapenko et Tieleman, « Multi-agent Communication meets Natural Language », ACL 2020, arXiv 2005.07064 (mai 2020). Un modèle de langue pré-entraîné est placé en self-play avec une récompense de tâche, et ses échantillons sont reranqués. L'article propose une taxonomie des types de dérive avec des mesures pour les détecter, et montre une meilleure communication avec les humains dans un jeu référentiel visuel — [arXiv](https://arxiv.org/abs/2005.07064v1) ; [ACL Anthology](https://aclanthology.org/2020.acl-main.685)
- Selon une synthèse ultérieure, l'évaluation humaine y révèle une dérive pragmatique : agents et humains interprètent différemment les mêmes énoncés — [Survey arXiv 2006.02419](https://arxiv.org/pdf/2006.02419) (rapporté par le résumé de recherche, non vérifié dans le texte)

### Inferences
- La taxonomie de Lazaridou et al. se transpose aux dessins. La dérive « syntaxique » correspond à des traits qui ne ressemblent plus à une écriture humaine, la dérive « sémantique » à un dessin qui ne représente plus ce qu'il prétend, et la dérive « pragmatique » à un dessin lisible mais compris autrement par l'humain que par l'agent. Le projet peut mesurer les trois séparément.
- Un modèle de traits gelé joue le rôle du « modèle de langue gelé » de Lee et al. Sa log-vraisemblance peut servir de terme anti-dérive, ce qui donne l'équivalent graphique exact de leur contrainte syntaxique.

### Gaps
- Je n'ai pas cherché les travaux de 2023 à 2026 sur la dérive en RLHF (pénalité KL, reward hacking du chain-of-thought). Ils sont pertinents mais hors du périmètre de cette note.

## 3. Génération apprise de traits, et usage d'un modèle de traits comme canal d'explication ou de plan

### Takeaway
La lignée des modèles de traits est bien établie : Graves en 2013 (LSTM avec MDN, écriture), Sketch-RNN en 2017 (VAE séquence à séquence, Quick, Draw!), puis des modèles par diffusion (ChiroDiff, SketchKnitter en 2023, StrokeFusion en 2025) et SketchAgent (un LLM qui dessine trait par trait, CVPR 2025). Ces modèles servent à générer des croquis, pas à porter le raisonnement d'un agent. Les travaux où une IA raisonne en dessinant (Visual Sketchpad, Whiteboard-of-Thought, Action-Sketcher en 2026) produisent leurs dessins par du code, des JSON ou des primitives (lignes, boîtes, flèches). Aucun n'utilise un stylo appris. Je n'ai trouvé aucun travail où un modèle de traits appris sur l'écriture humaine sert de canal à l'explication ou au plan d'un agent.

### Cited Findings
- Graves, « Generating Sequences With Recurrent Neural Networks », arXiv 1308.0850 (août 2013). Un LSTM avec mixture density network synthétise de l'écriture manuscrite — [arXiv](https://arxiv.org/abs/1308.0850) (cité de mémoire, URL non rouverte dans cette session)
- Ha et Eck, « A Neural Representation of Sketch Drawings » (sketch-rnn), arXiv 1704.03477 (avril 2017), ICLR 2018. C'est un VAE séquence à séquence avec un encodeur RNN bidirectionnel, entraîné sur des millions de dessins du jeu Quick, Draw! (moins de 20 secondes par dessin). Il est publié dans Magenta, puis dans Magenta.js — [arXiv](https://arxiv.org/abs/1704.03477v3) ; [Google Research blog](https://research.google/blog/teaching-machines-to-draw/) ; [Magenta](https://magenta.tensorflow.org/sketch_rnn)
- ChiroDiff (ICLR 2023, arXiv 2304.03785) est une diffusion non autorégressive sur des données chirographiques (trajectoires de stylo) en temps continu — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.03785)
- SketchKnitter (ICLR 2023) traite la génération de croquis vectoriels comme l'inverse d'une déformation des traits, et intègre un signal de reconnaissabilité dans le processus inverse — [ICLR](https://iclr.cc/virtual/2023/poster/11832)
- StrokeFusion (arXiv 2503.23752, 2025) encode chaque trait avec un vecteur et une UDF, puis applique une diffusion latente non ordonnée sur les traits — [arXiv](https://arxiv.org/html/2503.23752v4)
- SketchAgent (Vinker, Rott Shaham et al., arXiv 2411.17673, nov. 2024, CVPR 2025). Un LLM multimodal sans entraînement dessine trait par trait via un « langage de croquis » sur une grille, appris en contexte. Les dessins sont interactifs et modifiables par chat. Les limites rapportées sont des croquis non professionnels, plusieurs essais souvent nécessaires et des erreurs d'intention (un lapin à deux têtes) — [arXiv](https://arxiv.org/abs/2411.17673v1) ; [CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Vinker_SketchAgent_Language-Driven_Sequential_Sketch_Generation_CVPR_2025_paper.html) ; [MIT EECS](https://www.eecs.mit.edu/teaching-ai-models-the-broad-strokes-to-sketch-more-like-humans-do/)
- Visual Sketchpad (Hu, Shi et al., arXiv 2406.09403, NeurIPS 2024) est un « visual chain of thought ». Le LLM multimodal dessine des artefacts (lignes auxiliaires, tracés, boîtes) via du code et des outils de vision, puis raisonne dessus. Avec GPT-4o, il obtient 80,3 % sur V*Bench, 83,9 % sur BLINK spatial, et +12,7 % en moyenne sur les tâches de mathématiques — [arXiv](https://arxiv.org/html/2406.09403v2) ; [NeurIPS](https://neurips.cc/virtual/2024/102102)
- Whiteboard-of-Thought (Menon, Zemel et Vondrick, arXiv 2406.14562, EMNLP 2024). Le LLM multimodal dessine ses étapes de raisonnement en images via du code. Il atteint jusqu'à 92 % là où le chain-of-thought textuel de GPT-4o tombe à 0 % dans certains cas — [arXiv](https://arxiv.org/abs/2406.14562) ; [ACL Anthology](https://aclanthology.org/2024.emnlp-main.1117) ; [site](https://whiteboard.cs.columbia.edu/)
- Action-Sketcher (Tan et al., PKU/BAAI, arXiv 2601.01618, 4 janv. 2026). Un « Visual Sketch » (boîtes, points-clés, flèches émis en texte de type JSON puis rendus sur l'image) sert de plan explicite qui guide une politique robotique. Sans le sketch, le succès en simulation tombe à 9,8 %. Quand un superviseur humain corrige le sketch, la complétion monte (Tidy Table de 52 % à 75 %, Pour Tea de 27,6 % à 44 %). 61 % des échecs viennent de croquis inexacts. La lisibilité est affirmée mais pas mesurée par une étude humaine. Le modèle de traits n'est pas appris — [arXiv](https://arxiv.org/html/2601.01618v1)
- RT-Sketch (arXiv 2403.02709) et Sketch-to-Skill (UMD) vont dans le sens inverse : des croquis humains servent de but ou de trajectoire au robot. Ce ne sont pas des explications produites par le robot — [arXiv RT-Sketch](https://arxiv.org/pdf/2403.02709) ; [UMD](https://www.umiacs.umd.edu/news-events/news/umd-researchers-sketch-out-path-smarter-robots)
- Une étude du Florida Institute of Technology (2019) avec le robot NAO compare parole, gestes et dessin pour communiquer un plan de navigation. Le dessin y donne le meilleur succès de tâche (extrait tronqué) — [PDF FIT](https://cs.fit.edu/~msilaghi/pages/papers/2019_FCRAR_18_Rajaa_HumanRobotPlanCommunication.pdf)
- Une recherche ciblée (« pretrained sketch-rnn decoder as communication channel ») n'a renvoyé aucun article qui utilise un décodeur Sketch-RNN ou Graves pré-entraîné comme canal de communication émergente — [résultats de recherche ; plus proche : Lei et al. 2023, générateur GAN gelé](https://arxiv.org/html/2310.15597v1)

### Inferences
- La combinaison du projet n'apparaît dans aucune source trouvée. Elle réunit quatre éléments : (a) un stylo appris par l'agent lui-même (LSTM avec MDN), (b) utilisé comme canal du raisonnement, (c) optimisé pour une tâche, (d) avec une étude de la lisibilité sous cette optimisation. Chaque brique existe séparément : (a) chez Graves et Sketch-RNN, (b) chez Sketchpad, WoT et Action-Sketcher, (c) et (d) chez Mihai et Hare et Qiu et al. Ce qui est neuf, c'est l'assemblage. « Personne ne l'a jamais fait » ne peut pas être affirmé avec certitude, seulement « rien trouvé dans cette recherche ».
- Il y a un contraste utile à exploiter. Les visual chain of thought actuels dessinent via du code, donc leurs dessins sont lisibles par construction et ne peuvent pas dériver. Un stylo appris rend la dérive possible et mesurable, et c'est justement ce qui rend la question de la fidélité et de la lisibilité intéressante.

### Gaps
- Je n'ai pas vérifié les travaux de 2025 et 2026 sur la « visual chain of thought » générée par des modèles d'image (images générées pendant le raisonnement) ni s'ils utilisent des traits. La recherche n'a pas couvert ce point.
- Je n'ai pas trouvé de transformer « Sketch-RNN-like » récent appliqué à l'explication d'agents.

## 4. Évaluation humaine des explications par croquis : les humains peuvent-ils prédire le comportement de l'agent à partir de son dessin ?

### Takeaway
Je n'ai trouvé aucune étude où des humains prédisent le comportement d'un agent à partir d'un dessin produit par cet agent. Les évaluations humaines existantes mesurent soit la reconnaissance du référent dessiné (Mihai et Hare), soit la compréhension de politiques via des visualisations, des vidéos ou des résumés non dessinés. Le protocole « prédire l'action à partir du croquis » est donc une contribution possible du projet.

### Cited Findings
- L'évaluation humaine de Mihai et Hare porte sur l'identification de l'image cible et de sa classe à partir du croquis de l'agent (voir les chiffres en section 1), pas sur la prédiction d'un comportement — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.02067)
- PolicyExplainer (arXiv 2104.02818) est une interface visuelle interactive pour interroger un agent d'apprentissage par renforcement. Elle donne une meilleure confiance et une meilleure compréhension qu'une explication textuelle. Ce n'est pas du dessin — [arXiv](https://arxiv.org/abs/2104.02818v2)
- « Interestingness elements » (arXiv 1912.09007) produit des résumés vidéo du comportement d'un agent, avec une étude utilisateur sur la capacité à caractériser ce comportement — [arXiv](https://arxiv.org/pdf/1912.09007v2.pdf)
- Le résumé de politiques avec études humaines (arXiv 1905.13271) montre que l'efficacité dépend du modèle mental que l'humain utilise pour reconstruire la politique — [arXiv](https://arxiv.org/pdf/1905.13271.pdf)
- SketchXAI (arXiv 2304.11744) fait l'inverse : il explique les décisions d'un classifieur sur des croquis humains — [arXiv](https://arxiv.org/pdf/2304.11744)
- Action-Sketcher (2026) ne propose aucune étude formelle de lisibilité, seulement un protocole où l'humain corrige le croquis — [arXiv](https://arxiv.org/html/2601.01618v1)

### Inferences
- Un protocole naturel pour le projet s'inspire de 1905.13271 et de Mihai et Hare. On montre le croquis à des humains, on leur demande de prédire la réponse ou l'action de l'IA, puis on compare au hasard et à un témoin (texte ou croquis sans contrainte), en suivant l'évolution au fil de l'optimisation. Cela mesurerait la fidélité et la lisibilité en même temps.

### Gaps
- Je n'ai trouvé aucune étude qui teste la prédiction du comportement d'un agent à partir d'un dessin qu'il produit. La recherche couvrait les résumés et les premiers résultats, ce qui reste un balayage limité.
- Les tailles d'échantillon humain sont petites dans le seul précédent proche (6 participants chez Mihai et Hare).

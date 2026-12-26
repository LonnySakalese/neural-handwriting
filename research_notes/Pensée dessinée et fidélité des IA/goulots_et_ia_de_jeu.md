# Interpretable-by-design decision bottlenecks and the interpretability of game-playing AI

Notes current as of 26 Dec 2026. 17 search/fetch calls. Many details come from arXiv abstracts or search snippets, not full-text reads; this is flagged where it matters.

## 1. Concept Bottleneck Models (CBMs) and their known problems

### Takeaway
CBMs (Koh et al., ICML 2020) force the prediction through human-named concepts so people can read them and intervene on them. Since 2021 the main criticism has been "leakage": soft (continuous) concept values carry extra information, so the downstream predictor can use signals the human never sees. That undermines both faithfulness and interventions. By 2026 the debate has moved on: benchmarks measure leakage, and an ICML 2026 position paper argues that some leakage is "benign" or even necessary.

### Cited Findings
- Koh, Nguyen, Tang, Mussmann, Pierson, Kim, Liang, "Concept Bottleneck Models", ICML 2020 (PMLR 119). The model first predicts human-specified concepts, then predicts the label from those concepts. "By construction, we can intervene on these concept bottleneck models by editing their predicted concept values and propagating these changes to the final prediction." — [arXiv 2007.04612](https://arxiv.org/pdf/2007.04612v2)
- Margeloiu et al. (Cambridge, May 2021, preprint), "Do Concept Bottleneck Models Learn as Intended?" Using post-hoc methods, they show that learned concepts do not correspond to anything semantically meaningful in the input space. They link this to joint training, where the concept representations pick up extra information. — [arXiv 2105.04289](https://arxiv.org/pdf/2105.04289)
- Mahinpei et al. (Harvard, June 2021), "Promises and Pitfalls of Black-Box Concept Learning Models". They formalise **information leakage**: soft concept outputs encode information beyond the intended concept. They propose mitigations and note that none of them fully solves the problem. — [arXiv 2106.13314](https://arxiv.org/pdf/2106.13314.pdf)
- Shin et al. 2023, "A Closer Look at the Intervention Procedure of Concept Bottleneck Models", is a study of how and when interventions work. — [arXiv 2302.14260](https://arxiv.org/pdf/2302.14260v2)
- Sun et al. 2024, "Eliminating Information Leakage in Hard Concept Bottleneck Models with Supervised, Hierarchical Concept Learning" (SUPCBM), uses hard concepts plus label supervision and a hierarchical concept set to remove leakage. — [arXiv 2402.05945](https://arxiv.org/pdf/2402.05945)
- Parisini & Chakraborti 2025, "Leakage and Interpretability in Concept-Based Models", gives the first precise information-theoretic definition of leakage, with two measures: concepts-task leakage (CTL) and interconcept leakage (ICL). — [arXiv 2504.14094](https://arxiv.org/html/2504.14094v2)
- "Towards Reasonable Concept Bottleneck Models" (2025): with hard concepts, an intervention simply inserts the true value. With soft concepts, the convention from Koh et al. is to set activations to the 5th or 95th percentile. In other words, intervening on soft concepts is ill-defined. — [arXiv 2506.05014](https://arxiv.org/pdf/2506.05014)
- CBM-Bench (2026, snippet only): soft CBMs leak more information than hard ones, and high concept accuracy can limit leakage. Soft CBMs gain task accuracy "at the cost of higher intervention risk", while hard CBMs have lower intervention risk but are often limited in accuracy. The paper proposes a risk score that combines leakage, the expected performance gap and purity. — [arXiv 2611.39151](https://arxiv.org/pdf/2611.39151)
- Espinosa Zarlenga, "Position: In Defense of Information Leakage in Concept-based Models", ICML 2026 (PMLR 306, pp. 170158–170176; arXiv 9 June 2026). Argues that evidence that leakage harms interpretability is often inconclusive, and that when the concept set is incomplete, some "benign leakage" is necessary for accurate and intervenable models. — [arXiv 2606.10669](https://arxiv.org/abs/2606.10669); [PMLR](https://proceedings.mlr.press/v306/espinosa-zarlenga26a.html); [ICML poster](https://icml.cc/virtual/2026/poster/67045)

### Inferences
- For a gomoku "sketch bottleneck", the direct lesson is this: if the sketch is a continuous image or soft map, the decision head can hide information in faint strokes or pixel intensities (steganographic leakage). To claim faithfulness, the project should (a) binarise or discretise the sketch (hard bottleneck), and/or (b) measure leakage explicitly. One test: does a decoder trained on the discretised sketch reach the same move accuracy as the actual head? Others: CTL/ICL-style mutual-information tests, and interventions (edit a drawn threat and check the move changes accordingly).
- The hard-versus-soft accuracy trade-off documented in CBM-Bench predicts a measurable strength cost for a hard sketch. That cost is itself a reportable result.

### Gaps
- The full CBM-Bench paper was not read; its numbers are unverified (snippet only).
- Not searched: CEM (concept embedding models), Havasi et al. 2022 on leakage, or the work on "concept interventions" by Espinosa Zarlenga and others beyond the 2026 position paper.

## 2. Interpretable RL with bottlenecks, programmatic policies, Prism; the cost of interpretability

### Takeaway
SCoBots (NeurIPS 2024) is the reference "concept bottleneck for RL": objects, then relational concepts, then a decision tree, reported on par with deep RL on Atari, and it exposed a hidden misalignment in Pong. Programmatic or tree policies (PIRL 2018, INTERPRETER 2024) show that small editable policies can match their neural "oracles" on some tasks. No general guarantee exists, though, and earlier work showed performance drops. Prism (2026) is a post-hoc, cluster-based concept interface, not a hard bottleneck. None of these works is on a board game.

### Cited Findings
- Delfosse, Sztwiertnia, Rothermel, Stammer, Kersting, "Interpretable Concept Bottlenecks to Align Reinforcement Learning Agents" (SCoBots). arXiv January 2024 (v4 October 2024), NeurIPS 2024. The policy runs through successive bottlenecks: objects and their properties are extracted, then relational concepts, then a decision-tree policy distilled from a neural policy. The authors report performance "on par with deep RL agents" on Atari, and they used the bottleneck to find and fix a previously unknown misalignment in Pong. — [arXiv 2401.05821](https://arxiv.org/html/2401.05821v4); [NeurIPS page](https://neurips.cc/virtual/2024/104284); [poster](https://www.ml.informatik.tu-darmstadt.de/people/qdelfosse/papertrees/scobots/Scobots_Poster.pdf)
- Concept Bottleneck Policies (CBPs) for multi-agent RL (Atari, Melting Pot), proposed as intrinsically interpretable concept-based policy learning. — [arXiv 2311.01609](https://arxiv.org/pdf/2311.01609)
- Verma et al. 2018, "Programmatically Interpretable Reinforcement Learning" (PIRL): policies are written in a domain-specific language, which makes them interpretable and open to symbolic verification. — [arXiv 1804.02477](https://arxiv.org/pdf/1804.02477)
- Rudin et al., "Interpretable ML: Fundamental Principles and 10 Grand Challenges": "there are currently no general interpretable well-performing methods for deep reinforcement learning". PIRL showed "a drop in performance" for the rule-based policy. The paper poses as open whether an interpretable policy as accurate as the black box always exists. — [arXiv 2103.11251](https://arxiv.org/pdf/2103.11251)
- Kohler, Delfosse, Akrour, Kersting, Preux, INTERPRETER (2024): distils policies into oblique decision trees converted into editable Python programs. The authors report that these trees match their oracles on several tasks, and that the programs could be edited to correct misalignments on Atari. — [arXiv 2405.14956](https://arxiv.org/html/2405.14956v1)
- Kohler, Delfosse et al. 2025, "Evaluating Interpretable RL by Distilling Policies into Programs": a proxy for interpretability without human raters, based on inference time and memory. — [arXiv 2503.08322](https://arxiv.org/html/2503.08322v1)
- Orfanos & Lelis 2023: actor-critic with ReLU networks, translated into oblique-tree programmatic policies. — [arXiv 2308.02729](https://arxiv.org/pdf/2308.02729)
- Pravetz, "Prism: Policy Reuse via Interpretable Strategy Mapping in RL" (arXiv 2604.02353, listed as submitted 4 March 2026; single-author preprint). It clusters encoder features into K concepts with K-means, validates them post hoc by intervention (the reported number is truncated in the snippet: "69.4% action-…"), and uses them as a zero-shot transfer interface between agents. A review notes that one alignment variant scored 97.2% but was degenerate: it mapped every source concept to a single target concept, which gives a fixed-action policy. — [arXiv 2604.02353](https://arxiv.org/abs/2604.02353); [review](https://www.themoonlight.io/review/prism-policy-reuse-via-interpretable-strategy-mapping-in-reinforcement-learning)
- Surveys: Glanois et al. 2021 frame interpretable RL around interpretable inputs, interpretable models and interpretable decisions ([arXiv 2112.13112](https://arxiv.org/pdf/2112.13112v1)). A July 2025 XRL survey separates surrogate models from policies that are interpretable by design ([arXiv 2507.12599](https://arxiv.org/html/2507.12599v1)).

### Inferences
- The cost of interpretability is task-dependent and contested: it is roughly zero on some Atari games (SCoBots, INTERPRETER) and positive elsewhere (PIRL, Rudin). For gomoku, a fair experiment is the same network with and without the sketch bottleneck, at matched compute, with Elo or win-rate compared. That would be a clean contribution.
- Prism's concepts are discovered after training, not imposed. They are an interface, not a constraint, so Prism is not a precedent for "decide only through a human-readable intermediate".

### Gaps
- No interpretable-by-design RL bottleneck applied to a board game (chess, Go, gomoku) was found.
- The SCoBots per-game numbers (including games where SCoBots underperform) were not checked in full text.

## 3. Interpretability of game AIs (AlphaZero, Leela, Go, Othello-GPT, chess-GPT, MCTS, gomoku/tic-tac-toe)

### Takeaway
Game-AI interpretability is a mature, high-profile field, but almost all of it is **post hoc**: probing, patching and concept discovery inside black-box networks. Landmark results: McGrath et al. (PNAS 2022) found human chess concepts decodable in AlphaZero; Schut et al. (PNAS 2025) extracted new AlphaZero concepts and taught them to world champions; Jenner et al. (NeurIPS 2024) found causal look-ahead in Leela; Othello-GPT and chess-GPT showed linear, intervenable world models, with 2026 work questioning how causal those probes are. Gomoku and tic-tac-toe are nearly absent.

### Cited Findings
- **AlphaZero (chess)**
  - McGrath, Kapishnikov, …, Kramnik et al., "Acquisition of Chess Knowledge in AlphaZero", PNAS 119, e2206625119 (November 2022; arXiv November 2021). The method probes whether human concepts, labelled with Stockfish's evaluation function, are linearly decodable from AlphaZero's layers, tracks behaviour over training, and compares it with human history. Many human concepts can be partly reconstructed from the network. Kramnik contributed qualitative analysis of the openings. Different training runs preferred different openings (Berlin versus a6), so there is "no unique good chess player". — [PNAS/PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9704706); [arXiv 2111.09259](https://arxiv.org/abs/2111.09259v3)
  - The same paper reports threat-related concepts in early layers, with predictive power rising over the first blocks (snippet). — [arXiv 2111.09259](https://arxiv.org/pdf/2111.09259)
  - Schut, Tomasev, McGrath, Hassabis, Paquet, Kim, "Bridging the Human–AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero", arXiv October 2023, PNAS March 2025. They extract concept vectors by convex optimisation and keep only those that are *teachable* (another AI agent can learn them) and *novel* (unlike patterns in human games). Four top players, all current or former world champions, improved on concept prototype positions after studying them. The authors call the study a small proof of concept. — [PNAS/PMC12002201](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002201); [arXiv 2310.16410](https://arxiv.org/abs/2310.16410v1); [OATML](https://oatml.cs.ox.ac.uk/publications/202504_Schut_AZConcepts.html)
- **Leela Chess Zero**
  - Jenner, Kapur, Georgiev, Allen, Emmons, Russell, "Evidence of Learned Look-Ahead in a Chess-Playing Neural Network", NeurIPS 2024 (arXiv June 2024). Leela's policy network internally represents future moves of the optimal line, and these representations are causally important (shown by activation patching). A simple probe predicts the optimal move two turns ahead with 92% accuracy on puzzles with a single best line. Caveats: the puzzles are filtered to positions Leela solves, there is no claim this happens in every position, and one author wrote that they did not make much progress on understanding how Leela works overall. — [arXiv 2406.00877](https://arxiv.org/html/2406.00877v1); [NeurIPS PDF](https://proceedings.nips.cc/paper_files/paper/2024/file/37d9f19150fce07bced2a81fc87d47a6-Paper-Conference.pdf); [AF post](https://www.alignmentforum.org/posts/GfwdBoaLw3ef3zBqe/evidence-of-learned-look-ahead-in-a-chess-playing-neural)
  - Cruz 2025 extends this to the 5th and 7th future moves and finds look-ahead highly context-dependent. — [arXiv 2505.21552](https://arxiv.org/abs/2505.21552)
  - IJCAI 2023: a top engine's evaluation network statically detects certain threats. — [IJCAI 2023 #541](https://ijcai.org/proceedings/2023/541.md)
- **Go**
  - 2023: extraction of "interaction primitives" between stones from a Go value network, so that humans can learn from it. — [arXiv 2310.09838](https://arxiv.org/abs/2310.09838v1); related project at [Warwick](https://warwick.ac.uk/fac/cross_fac/eduport/edufund/projects/yang/projects/explaining-how-a-neural-network-play-the-go-game-and-let-people-learn/)
  - No KataGo-specific interpretability paper surfaced in the searches (gap).
- **Othello-GPT and chess-GPT (world models)**
  - Li et al., "Emergent World Representations" (arXiv October 2022, ICLR 2023). A GPT trained on legal Othello move sequences builds an internal board state. Non-linear probes decode it well, while linear probes are poor, and interventions on the representation change the output. — [arXiv 2210.13382](https://arxiv.org/html/2210.13382v5)
  - Nanda, Lee, Wattenberg 2023, "Emergent Linear Representations in World Models of Self-Supervised Sequence Models": the board is linearly encoded relative to the player to move ("mine/yours"), not as black/white. They also find a linear "flipped" feature. — [arXiv 2309.00941](https://arxiv.org/pdf/2309.00941v1)
  - Hazineh et al. 2023: linear world models appear even in a 1-layer Othello-GPT. — [arXiv 2310.07582](https://arxiv.org/html/2310.07582v2)
  - Karvonen 2024 (ACL SRW), chess-GPT trained on 16 million Lichess games: linear probes recover the board, probe-based interventions work, and the model estimates player Elo. — [arXiv 2403.15498](https://arxiv.org/html/2403.15498v2); [ACL](https://aclanthology.org/2024.acl-srw.48.pdf)
  - 2026 caveat: "Verification of the Implicit World Model in a Generative Model via Adversarial Sequences" reports that linear board-state probes have a *limited causal connection* to the model's predictions. — [arXiv 2602.05903](https://arxiv.org/html/2602.05903v1)
- **Explaining search (MCTS)**
  - Kowalski, Winands, Wiśniewski, Reda, Wilbik, "Towards Explaining Monte-Carlo Tree Search by Using Its Enhancements" (arXiv June 2025): knowledge-free explanations derived from MCTS enhancements, as a proof of concept. The search snippet of the HTML version showed a gomoku position with explanation data; the abstract does not name the games, so this is unconfirmed. — [arXiv 2506.13223](https://arxiv.org/html/2506.13223v1)
- **Tic-tac-toe**
  - A 2026 preprint studies RL-trained language models on tic-tac-toe ("Reasoning or Pattern Exploitation?"), with a chain of thought followed by a move. It is about LLM reasoning, not threat representation. — [arXiv 2610.39182](https://arxiv.org/pdf/2610.39182)
  - Axiomatic validation of mechanistic interpretations (2024) uses small game models. — [arXiv 2407.13594](https://arxiv.org/pdf/2407.13594)
- **Gomoku**: no paper on interpretable neural gomoku or threat-explanation was found in these searches.

### Inferences
- High-profile game interpretability (DeepMind PNAS papers, Leela, Othello) is post hoc: it *finds* concepts in an unconstrained network. A gomoku agent constrained to decide *through* a readable threat sketch flips the direction (by design rather than post hoc). The relevant comparison is CBMs and SCoBots, not probing.
- The 2026 challenge to probe causality (2602.05903) strengthens the case for bottlenecks: probing cannot guarantee the representation is used, while a hard bottleneck guarantees that *only* the sketch is used, assuming leakage is controlled.
- Gomoku has a classical threat vocabulary (open three, four, double threats, VCF/VCT), which makes a *ground-truth concept set* cheap to compute. That makes concept accuracy, completeness and leakage measurable, which is rare.

### Gaps
- KataGo and Go concept probing were not covered beyond 2310.09838.
- Gomoku and Connect-Four interpretability: nothing found. That suggests, but does not prove, a gap.

## 4. Has anyone made a game agent whose policy is forced through a visual or sketched plan?

### Takeaway
No board-game or game-playing agent was found whose policy is forced through a drawn or visual plan and evaluated for faithfulness. The closest precedents are in robotics (Action-Sketcher, January 2026: a policy that reasons, then sketches arrows and boxes on the image, then acts), in emergent-drawing referential games (2021), in visual planning (ICLR 2026) and in object-level concept bottlenecks for Atari (SCoBots). None of them measures how faithful the sketch is to the decision.

### Cited Findings
- Tan et al., "Action-Sketcher: From Reasoning to Action via Visual Sketches for Long-Horizon Robotic Manipulation", arXiv 2601.01618, 4 January 2026. A See-Think-Sketch-Act loop: the VLA policy draws a "Visual Sketch" (points, boxes, arrows, typed relations) over camera views. A token-gated mechanism decides when to sketch, revise or act. Training includes sketch-to-action RL. The authors claim "interpretability via editable sketches". The abstract gives **no quantitative faithfulness metric** and does not say whether the sketch is a hard bottleneck. — [arXiv 2601.01618](https://arxiv.org/abs/2601.01618)
- The same paper contrasts itself with ThinkACT, whose plan is a latent humans cannot edit (snippet). — [arXiv 2601.01618](https://arxiv.org/pdf/2601.01618)
- "Learning to Draw: Emergent Communication through Sketching" (2021): agents communicate by drawing in a referential game, and a pilot study tests whether humans can read the drawings. — [arXiv 2106.02067](https://arxiv.org/pdf/2106.02067)
- ICLR 2026 visual planning paper: planning purely through visual states, trained with two-stage RL; it argues that textual plans can be verbose and inaccurate. — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/3de60dc2ff7ac8866e805bbf457e2291-Paper-Conference.pdf)
- "Sketches" in classical planning are *rule* sketches (subgoal decompositions) learned with deep RL. They are symbolic, not drawn. — [arXiv 2412.08574](https://arxiv.org/pdf/2412.08574)

### Inferences
- The novel point is the combination: (1) a board-game agent, (2) a *hard* human-readable visual bottleneck (threat and plan sketch), (3) *measured* faithfulness (leakage tests, interventions on the sketch, a sketch-only decoder, an accuracy and Elo cost relative to an unconstrained baseline). Each ingredient exists on its own (CBMs, SCoBots, Action-Sketcher, McGrath/Schut), but no work combining them was found.
- Honest positioning: the idea is "a CBM or SCoBots, with a drawn spatial concept map, applied to gomoku". The scientific value lies in the faithfulness measurement and the cost curve more than in the bottleneck itself. Reviewers will cite Koh 2020, Mahinpei 2021, SCoBots 2024 and Espinosa Zarlenga 2026.

### Gaps
- The search cannot prove absence. Hobby or unpublished projects (GitHub, blogs) and non-English work were not searched exhaustively.
- Whether Action-Sketcher's sketch is a strict bottleneck needs a full-text read.

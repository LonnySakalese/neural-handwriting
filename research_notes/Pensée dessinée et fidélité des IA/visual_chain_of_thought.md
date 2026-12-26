# Visual chain of thought: AI systems that draw to reason, and whether the drawings are faithful

(Research done 2026-12-26. About 17 search/fetch calls. Most details come from arXiv abstract pages and search snippets; full PDFs were read only where noted.)

## What do the main "reason by drawing" systems do exactly (Visual Sketchpad, Whiteboard-of-Thought, SketchAgent, o3 "thinking with images", MVoT, Visual Planning, Latent Sketchpad, Zebra-CoT/ThinkMorph)?

### Takeaway
The field splits into three ways of producing the intermediate image. (1) The LLM writes code or calls tools: Visual Sketchpad, Whiteboard-of-Thought, OpenAI o3 crop/zoom, and SketchAgent's stroke strings. (2) The model emits image tokens or uses diffusion/flow inside a unified model: MVoT, Visual Planning, Zebra-CoT-trained models, ThinkMorph. (3) The model produces latent visual tokens, decoded to a sketch only for inspection: Latent Sketchpad and Sketch-in-Latents. Almost all of these interleave text and image, so the answer **has access to** the drawing without being **forced to go through** it. The one clear near-exception is Visual Planning ("think only with images").

### Cited Findings
- **Visual Sketchpad** (Hu, Shi, Fu, Roth, Ostendorf, Zettlemoyer, Smith, Krishna; arXiv June 13, 2024; NeurIPS 2024):
  - Gives multimodal LMs a sketchpad and drawing tools. The model draws "lines, boxes, marks" and can call specialist vision models, such as detectors and segmenters, rather than using text-to-image models.
  - Reports +12.7% average on math tasks and +8.6% on vision tasks. GPT-4o with Sketchpad reaches 80.3% on V*Bench and 83.9% on BLINK spatial reasoning.
  - Its tasks include geometry, function graphs and **chess**. — [arXiv 2406.09403](https://arxiv.org/abs/2406.09403)
  - Chess boards are rendered from FEN notation, so the drawing is code-rendered, not free-hand. — [arXiv html (search snippet)](https://arxiv.org/html/2406.09403)
- **Whiteboard-of-Thought** (Menon, Zemel, Vondrick, Columbia; arXiv June 2024; EMNLP 2024):
  - The MLLM writes drawing code, the code is executed, and the resulting image is fed back to the model before it answers.
  - GPT-4o with text chain of thought scores as low as 0% on some tasks, while WoT reaches up to 92% on those same tasks. — [arXiv 2406.14562](https://arxiv.org/abs/2406.14562), [ACL Anthology](https://aclanthology.org/2024.emnlp-main.1117), [project](https://whiteboard.cs.columbia.edu/)
- **SketchAgent** (Vinker, Rott Shaham, Zheng, Zhao, Fan, Torralba; arXiv Nov 2024; CVPR 2025):
  - Uses an off-the-shelf multimodal LLM (e.g., Claude 3.5 Sonnet) with no training, taught through in-context examples.
  - Draws **stroke by stroke** in a string-based sketching language: each stroke is a sequence of grid coordinates, rendered to vector graphics, and the model can stop when it chooses.
  - Supports collaborative drawing with a human (about 3.5 s per stroke, about $0.05 per sketch).
  - Its goal is **sketch generation, not reasoning**. The strokes come from an LLM emitting text coordinates, not from a learned pen model. — [arXiv 2411.17673](https://arxiv.org/abs/2411.17673), [CVPR page](https://openaccess.thecvf.com/content/CVPR2025/html/Vinker_SketchAgent_Language-Driven_Sequential_Sketch_Generation_CVPR_2025_paper.html), [MIT News](https://news.mit.edu/2025/teaching-ai-models-to-sketch-more-like-humans-0602)
- **OpenAI o3 / o4-mini "Thinking with images"** (April 16, 2025):
  - OpenAI says these are its first models that "think with images in their chain-of-thought", transforming user images with tools such as crop, zoom and rotate.
  - This is manipulation of the input image, not drawing new content. — [OpenAI](https://openai.com/index/thinking-with-images/)
  - The crop/zoom/rotate wording was seen only in a localized version of the page during this search. — [OpenAI zh-Hant](https://openai.com/zh-Hant-HK/index/thinking-with-images/)
- **Survey "Thinking with Images for Multimodal Reasoning"** (Su et al., arXiv June 30, 2025): frames the field as three stages of growing autonomy: external tool use, then programmatic visual manipulation, then intrinsic imagination. — [arXiv 2506.23918](https://arxiv.org/abs/2506.23918v3)
- **MVoT, "Imagine while Reasoning in Space: Multimodal Visualization-of-Thought"** (Chengzu Li et al., Microsoft Research / Cambridge; arXiv Jan 2025; ICML 2025):
  - Anole-7B (built on Chameleon) generates **interleaved image tokens** that visualize intermediate states, trained with a "token discrepancy loss".
  - Tasks are Maze, **FrozenLake** and MiniBehavior, i.e. grid planning and navigation.
  - Reports beating text CoT by more than 20% in hard settings. — [arXiv 2501.07542](https://arxiv.org/abs/2501.07542), [PMLR](https://proceedings.mlr.press/v267/li25cz.html), [IEEE Spectrum](https://spectrum.ieee.org/visual-reasoning-in-ai)
  - Follow-up: SVoT (State-aware Visualization-of-Thought, 2026) adds RL on the same kind of grid domains. — [arXiv 2606.11770](https://arxiv.org/html/2606.11770v1)
- **"Visual Planning: Let's Think Only with Images"** (Yi Xu, Chengzu Li, Zhou, Wan, Zhang, Korhonen, Vulić; arXiv May 16, 2025; ICLR 2026 Oral):
  - Planning is done as a **sequence of images with no textual reasoning steps**, using VPRL (GRPO-based RL post-training of a large vision model).
  - Tasks are FrozenLake, Maze and MiniBehavior. The authors report that it beats all text-only planning variants.
  - The abstract presents it as a supplement to language reasoning, not a replacement. — [arXiv 2505.11409](https://arxiv.org/abs/2505.11409)
- **Latent Sketchpad** (Huanyu Zhang et al., arXiv Oct 28, 2025):
  - The MLLM interleaves text with autoregressively generated **visual latents** from a "Context-Aware Vision Head".
  - A separately pretrained Sketch Decoder (AlignerNet plus a frozen VAE decoder) turns the latents into sketches **for interpretability**. The backbone stays frozen.
  - It introduces a MazePlanning dataset and reports performance comparable to or better than the backbone (Gemma3, Qwen2.5-VL). — [arXiv 2510.24514](https://arxiv.org/abs/2510.24514v1)
  - Related work: Sketch-in-Latents (SkiLa, arXiv Dec 18, 2025) generates latent sketch tokens as visual thoughts. — [arXiv 2512.16584](https://arxiv.org/abs/2512.16584v1)
- **Zebra-CoT** (Ang Li et al., arXiv July 2025; ICLR 2026):
  - 182,384 interleaved text-image reasoning traces covering 18 domains and more than 50 tasks, including a "visual logic and strategic games" category with **chess**.
  - Hugging Face also hosts Chess, Connect-Four and Checkers subsets.
  - Fine-tuning Anole-7B on it gives +12% on its own test set and up to +13% on VLM benchmarks. — [arXiv 2507.16746](https://arxiv.org/pdf/2507.16746), [ICLR 2026](https://iclr.cc/virtual/2026/poster/10008540), [HF](https://huggingface.co/multimodal-reasoning-lab)
- **ThinkMorph** (arXiv Oct 2025): BAGEL-7B-MoT fine-tuned on interleaved text-image CoT, where the image is produced by a diffusion/flow head. It is used as the main subject in "Sketch, Don't Paint" (see the next section). — [arXiv 2510.27492](https://arxiv.org/pdf/2510.27492), [arXiv 2611.21812](https://arxiv.org/html/2611.21812)
- **"Think in Strokes, Not Pixels"** (Lei Zhang et al., Meta and others; arXiv April 6, 2026):
  - Despite the title, this is **image generation** framed as an interleaved loop: plan, then draft, then reflect, then refine.
  - Its "strokes" appear to be image-level drafts, not pen strokes, and the abstract reports no faithfulness metric. — [arXiv 2604.04746](https://arxiv.org/abs/2604.04746)

### Inferences
- Bottleneck versus access:
  - In Sketchpad, WoT, MVoT, Zebra-CoT, ThinkMorph and Latent Sketchpad, the final text answer is conditioned on the full context: question, text thoughts and image. The model **may** use the drawing but is never forced to.
  - Visual Planning is the closest to a bottleneck, because the plan *is* the image sequence. Whether actions are read off the images by a separate parser was not verified from the full paper.
- What produces the drawing:
  - Code or tools: Sketchpad, WoT, o3.
  - LLM-emitted coordinate strings: SketchAgent.
  - Discrete image tokens: MVoT, Anole/Zebra-CoT.
  - Diffusion or flow: ThinkMorph, Wan-R1.
  - Latent features with a VAE decoder: Latent Sketchpad.
  - None of these is a dedicated learned pen/stroke model.

### Gaps
- The full papers of Visual Planning and MVoT were not read. The exact action-extraction mechanism and per-task numbers are unconfirmed.
- "Reasoning with Image Generation" as an exact title was not specifically located. Related items found are ThinkMorph, "Sketch, Don't Paint" and the "Thinking with Images" survey. Chern et al. "Thinking with Generated Images" (2025) was not checked in this pass.

## What do faithfulness studies of visual thinking measure and find (arXiv 2510.23482 and similar)?

### Takeaway
The few studies that exist find that visual intermediates are often **decorative**: corrupting or removing them barely changes answers on many benchmarks. The main exception is spatial planning (VSP), where removing the visual thought collapses accuracy. Only a handful of papers (late 2025 to late 2026) intervene causally on the drawing.

### Cited Findings
- **"On the Faithfulness of Visual Thinking: Measurement and Enhancement"** (Zujing Liu, Junwen Pan, Qi She, Yuan Gao, Guisong Xia; arXiv Oct 27, 2025; v2 Oct 30, 2026; listed as NeurIPS 2026 poster):
  - Method: separate interventions on the visual and textual parts of RFT-trained interleaved MCoT, measuring how much predictions change.
  - Finding: predictions **barely change under visual intervention but change significantly under textual intervention**. Visual cues are often inaccurate even when the answer is correct, and accuracy barely moves when they are corrupted.
  - Metric: an LVLM-judged visual-faithfulness metric scoring **relevance** and **sufficiency**.
  - Cause, per the authors: the RFT reward checks the format of interleaved cues, not their correctness.
  - Fix: **SCCM (Sufficient-Component Cause Model) learning** rewards visual components that are sufficient on their own to reach the answer, while staying minimal. It is annotation-free and plug-and-play, and improves visual faithfulness. — [arXiv 2510.23482](https://arxiv.org/abs/2510.23482), [code](https://github.com/EugeneLiu01/Faithful_Thinking_with_Image)
  - Note: their "visual thoughts" are mainly **crops/regions of the input image** (o3-style), and the visual intervention replaces cropped regions with noise. These are not generated drawings. — [search snippet of arXiv html](https://arxiv.org/html/2510.23482v1)
- **"Sketch, Don't Paint: Allocating Test-Time Compute in Generative Visual Reasoning"** (Sheng Lu, Guangpin Tao, Tong Lu, Ying Tai, Nanjing Univ.; arXiv Nov 16, 2026):
  - Setup: input and pre-thought text are held fixed and only the rendering is varied. Conditions are full render, k-step draft, re-render from new noise, **blind** (thought omitted), and replacement with noise, a blank canvas, or the input image. The authors compare this to Lanham et al. 2023 truncation probes for text CoT.
  - Models: ThinkMorph (BAGEL-7B-MoT, 49 flow steps), Wan-R1 (Wan2.2-TI2V-5B plus LoRA) and VideoRLVR.
  - **Causal:** on VSP spatial planning, ThinkMorph drops from 72.2% to 24.2% when the thought is omitted.
  - **Decorative:** on VisPuzzle, BLINK-Jigsaw, MMVP and ChartQA, omitting the thought changes accuracy by 2.0 points or less and roughly halves latency.
  - **Harmful:** on VStar, omitting the thought raises accuracy from 58.1% to 64.9%.
  - Planning tasks covered: VSP, VR-Bench maze and **Sokoban**, and VideoRLVR mazes.
  - Proposes a training-free "sketch-and-vote" rule: low-step drafts plus voting.
  - Does **not** study stroke/vector sketches; its "sketches" are low-step diffusion renders. — [arXiv 2611.21812](https://arxiv.org/html/2611.21812)
- **"Journey Before Destination: On the importance of Visual Faithfulness in Slow Thinking"** (Uppaal et al., Amazon; arXiv Dec 13, 2025):
  - Splits text reasoning chains into perception and reasoning steps. VLM judges score whether each **textual perception step** is grounded in the image, giving an "Unfaithful Perception Rate" validated by human meta-evaluation.
  - A self-reflection procedure regenerates unfaithful steps and lowers that rate without hurting accuracy.
  - Concerns textual descriptions of the image, **not generated drawings**. — [arXiv 2512.12218](https://arxiv.org/abs/2512.12218)
- Text-CoT precedent: in four-in-a-row, extracted LLM search trees show move choices are best explained by a myopic model that ignores the deeper nodes written in the trace. The written plan does not drive the move (NeurIPS 2026 poster). — [NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/154324)

### Inferences
- Across both causal studies, visual intermediates matter when the task is genuinely spatial or sequential (VSP, mazes) and are decorative elsewhere. This mirrors text-CoT unfaithfulness findings.
- No study found measures faithfulness for **free-hand or stroke-drawn** intermediates. Existing measurements target crops (2510.23482), diffusion renders (2611.21812) or text perception steps (2512.12218).
- None of the measured systems uses an architectural bottleneck. Faithfulness is assessed after the fact by intervention. The alternative is to build it in by making the decision a function of the drawing alone.

### Gaps
- The full text of 2510.23482 (benchmark names, exact flip rates, model names) was not read. The abstract does not name the models.
- No study was found that compares bottleneck and non-bottleneck architectures for drawing-based reasoning.

## Is there any work where the drawing is made stroke by stroke by a learned pen model (not code, not diffusion) and serves as the reasoning medium?

### Takeaway
**Not found.** Learned stroke models exist (sketch-rnn, learned-to-draw agents in emergent communication) and LLM stroke drawers exist (SketchAgent). However, none of the sources found uses a learned pen model's strokes as an intermediate **reasoning** step that a decision depends on. The closest analogue is emergent-communication work, where a drawing made of strokes *is* a bottleneck, but between two agents rather than inside one agent's reasoning.

### Cited Findings
- **sketch-rnn** (Ha & Eck, Google Brain, 2017) models drawings as sequences of pen-stroke vectors (5-element points) and can complete partial drawings. It is a generative or completion model, not a reasoning model. — [arXiv 1704.03477](https://arxiv.org/abs/1704.03477), [Google blog](https://research.google/blog/teaching-machines-to-draw/)
- **"Learning to Draw: Emergent Communication through Sketching"** (Mihai & Hare, NeurIPS 2021):
  - In a referential game, a sender network draws with a small number of **strokes**, through a differentiable rasteriser, and a receiver must pick the target image from that drawing alone. The sketch is therefore a strict **communication bottleneck**, learned end-to-end.
  - Ablations cover 5, 10 or 20 strokes. A shape bias gives more interpretable drawings. — [arXiv 2106.02067](https://arxiv.org/abs/2106.02067v2), [NeurIPS](https://neurips.cc/virtual/2021/poster/28081)
- **SketchAgent** draws stroke by stroke, but the strokes are LLM-emitted text coordinates and the purpose is sketching, not reasoning. — [arXiv 2411.17673](https://arxiv.org/abs/2411.17673)
- A targeted search for vector-stroke sketches as chain of thought returned only sketch-rnn and vector-sketch recognition papers. — [search: sketch-rnn](https://arxiv.org/abs/1704.03477), [Sketch-R2CNN](https://arxiv.org/pdf/1811.08170)
- The related-work section of "Sketch, Don't Paint" (Nov 2026) lists only tool-based sketching (Sketchpad, WoT), latent sketching (Latent Sketchpad) and diffusion renders. It mentions no stroke-model reasoning. — [arXiv 2611.21812](https://arxiv.org/html/2611.21812)

### Inferences
- Combining a learned pen model's stroke-by-stroke drawing as the **only** input to the decision with a causal faithfulness test appears unoccupied in the literature found, as of Dec 2026. It would sit at the intersection of emergent-communication sketching (Mihai & Hare) and visual-CoT faithfulness (2510.23482, 2611.21812).
- Absence from searches is not proof of absence. Workshop papers or non-arXiv work could exist.

### Gaps
- Pictionary-style emergent graphical convention work (e.g., Qiu et al. 2022) and other drawing-bottleneck communication papers were not verified in this pass.
- Semantic Scholar was not queried directly.

## Is there any work using sketches as reasoning in board games or game-playing agents?

### Takeaway
Only in a weak sense. Visual Sketchpad renders chess boards from FEN via code, Zebra-CoT includes chess, Connect-Four and Checkers traces with generated board images, and visual-planning work covers grid puzzles (FrozenLake, Maze, Sokoban). **No game-playing agent was found that sketches free-hand (strokes) as its reasoning before choosing a move**, and none that measures whether its moves causally depend on such sketches. The only causal visual-thought measurements on game-like tasks are the "Sketch, Don't Paint" results on VSP, mazes and Sokoban, which use diffusion renders.

### Cited Findings
- Visual Sketchpad covers chess among its math tasks, with boards drawn from FEN. — [arXiv 2406.09403](https://arxiv.org/abs/2406.09403), [html](https://arxiv.org/html/2406.09403)
- Zebra-CoT has a strategic-games category (chess) plus Chess, Connect-Four and Checkers subsets on Hugging Face. — [arXiv 2507.16746](https://arxiv.org/pdf/2507.16746), [HF](https://huggingface.co/multimodal-reasoning-lab)
- MVoT and Visual Planning cover FrozenLake, Maze and MiniBehavior. — [arXiv 2501.07542](https://arxiv.org/abs/2501.07542), [arXiv 2505.11409](https://arxiv.org/abs/2505.11409)
- "Sketch, Don't Paint" covers VSP, VR-Bench maze and Sokoban, and finds visual thoughts causal on VSP. — [arXiv 2611.21812](https://arxiv.org/html/2611.21812)
- LVLM-Playground (ICLR 2025) evaluates VLMs on six games including tic-tac-toe and chess. Models handle tic-tac-toe but struggle with Gomoku and chess. No sketching is involved. — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/27881a19f100fdbf57f0ba1c3d499b08-Paper-Conference.pdf)
- Pre-LLM: Hinrichs & Forbus (2014) taught a system tic-tac-toe using language plus human sketching. There the human sketches, not the agent. — [QRG PDF](https://qrg.northwestern.edu/papers/Files/QRG_Dist_Files/QRG_2014/Hinrichs-Forbus-ACS14.pdf)
- A search for agents that sketch a plan before acting in board games returned only text-planning game agents (Clue, four-in-a-row search trees, SAGE). — [NeurIPS 2026 four-in-a-row](https://neurips.cc/virtual/2026/loc/sydney/poster/154324), [SAGE](https://arxiv.org/pdf/2609.34342)

### Inferences
- In games, "visual thought" so far means a rendered board state (code or image tokens), not a hand-drawn sketch of intent such as arrows or circled threats. No source found has an agent draw such a sketch and act from it alone.

### Gaps
- Chess-specific accuracy for Zebra-CoT-trained models was not checked.
- Whether any 2026 workshop paper does stroke-sketch reasoning for tic-tac-toe or chess is unverified.

# neural-handwriting

**English** | [Français](README.fr.md)

![The network writing “neural-handwriting” with a pen](docs/images/neural-handwriting.gif)

**[Try it in your browser →](https://lonnysakalese.github.io/neural-handwriting/)** Type a text and the network writes it, with nothing to install.
The story, failures included: [a handwriting network in pure NumPy, scored against 60 real people](docs/article.md).

**Neural networks that express themselves in strokes: they write with a pen, and they draw their reasoning.**

Everything is built by hand and runs locally on a plain CPU. No large pretrained model: every network is written, trained and
tested here, mostly in NumPy with hand-written backpropagation.

![Lab dashboard](docs/images/en/tableau-de-bord.png)

## Projects

| Project | In one sentence | Status |
|---|---|---|
| [Pen handwriting](ecriture/) | A pure-NumPy LSTM draws every character with a pen, one movement at a time. | 80 characters, **69 at human level** (legibility, no assistance) |
| [Joined-up letters](ecriture/README.md#attacher-les-lettres) | A second network connects the letters of a word without lifting the pen. | groups 1 to 4 of 6 validated |
| [Drawn reasoning](morpion/) | A gomoku (five-in-a-row) AI must decide by looking only at its own drawing: does the drawing really show what decides its move? | ongoing research, 6 experiments |

The lab website opens in English; the **FR | EN** button at the bottom of the menu switches to French. The detailed docs of each project are in French.

## Pen handwriting

The network learns from the pen movements of 60 people (UJI Pen Characters), then writes in the style of one of them.
Four networks (lowercase, uppercase, digits, punctuation): 160-unit LSTM, mixture of 10 Gaussians, about 158,000 parameters each.
A controller can help it put the pen back down, but **the official score is always that of the network alone**, measured on fresh samples.

A judge can be wrong, though. Before trusting its score, we tested it on real human handwriting from people it had never seen
(`python -m ecriture.humains`): it reads only **93.5%** of them, mostly confusing W/w, O/o, Z/z.
Real people therefore become the reference: a character is **at human level** if the network is read at least as well as they are.

| | At human level | Network alone | Real people, same judges |
|---|---|---|---|
| Lowercase | 26 / 26 | 99.6% | 94.0% |
| Uppercase | 21 / 26 | 97.5% | 88.8% |
| Digits | 9 / 10 | 98.6% | 96.9% |
| Punctuation | 13 / 18 | 97.6% | 97.6% |
| **Total** | **69 / 80** | **98.3%** | **93.5%** |

The 11 characters below human level reach 99.4% of that level on average; the furthest are `'`, `?`, `Q` and `D`, the next targets.
This score measures **legibility** (can you tell which letter it is?), not resemblance to a human hand: the network always writes
in the same regular style, while every person writes in their own way.

The judges read one character at a time, so a second measure looks at the **whole page** (`python -m ecriture.page`):
how regular the letters are with each other, compared with the same 60 people (lower is more regular).

| Spread | 60 people (median) | Imitated person | Network alone |
|---|---|---|---|
| Baseline (x-heights) | 0.16 | 0.15 | 0.16 |
| Size of small letters | 17% | 14% | 13% |
| Slant (each letter compared with itself) | 2.4° | 2.4° | 2.2° |

All three are at human level. A first version mixed the slant of all tall letters and wrongly found the network irregular;
but a b and an l do not lean the same way by nature, so each letter is now compared with itself. In sentences, a small layout step sets each character
on the line (a shift only; the shapes are the network's), and pages are written at care 0.9, which the judges also read
better: 99.1% against 98.3% at 0.8, the setting of the official scores (log sheets D4 and E10).

![The network writes a sentence](docs/images/en/ecrire.png)

**Your own handwriting.** On the *Your handwriting* page, you write each character twice; the network then writes in a style
close to yours, in 1 to 2 minutes. The network itself does not change: only a style fingerprint of 24 numbers per network
is learned (`ecriture/style.py`), and your letters stay on your computer. Tested on 10 UJI writers (learned on their first
trial, checked on the second, never seen), the fingerprint explains their handwriting better than the average style in 37
cases out of 40. Honest limit: it stays legible at the level of real people for letters (95.8% lowercase, 87.7% uppercase),
but below them for digits and punctuation (93.0% and 91.4%, against 99% for the imitated style), and it can only mix the
60 styles it knows, not invent a very different one (log sheet E11).

What helped most: learning in small groups of letters, a state machine that tells the network where it is in the letter,
two independent judges (shape and gesture), and aiming at the previous stroke when the pen comes back down. Details in
[ecriture/README.md](ecriture/README.md), and the log book in [docs/journal-ecriture.md](docs/journal-ecriture.md).

## Drawn reasoning

A game AI split in two: one part looks at the board and draws, the other sees **only the drawing** and picks the square.
Everything that decides the move must go through the drawing, so it can be tested: erase a mark, move it, show a blank canvas.

![The network draws the diagram of the game](docs/images/en/pensee-dessinee.png)

| Experiment | What the decider sees | Same move as the engine | Takeaway |
|---|---|---|---|
| Baseline | the board | 46.8% | beats its teacher (depth-2 search) 12 times out of 20 without any search |
| Draw what it sees | — | — | 96.4% of diagrams perfect |
| Play from its diagram | the lines, without the stones | 37.3% | sees the four but not the empty square that completes it |
| Free marks | lines + 3 marks | 39.0% | points at stones; marks mostly decorative |
| Blurred then sharp | same | 37.1% | invents an "I play here" arrow; the blur hides information |
| Arrow forbidden | same | 30.9% | the rule leaked the answer: it reads the hole left by the eraser |

Failures are kept: each one exposed a trap that the measurements caught. Method, metrics and literature review:
[morpion/README.md](morpion/README.md) and [reports/](reports/).

![Playing against the engine, which scribbles its thinking](docs/images/en/morpion.png)

## Run it

Python 3.11 or later, on Windows, macOS or Linux.

    pip install -r requirements.txt
    python -m ecriture.serveur

The lab opens at http://127.0.0.1:8766 (on Windows: double-click `Lancer.bat`).
The handwriting data downloads itself on the first training run.

    python -m ecriture.animer "Hello world!" hello.gif     # a GIF of the network writing your text

The GIF above was made this way (network alone, letters joined, `--graine 1`). The live demo (`demo/`) runs the same Python code in the browser with Pyodide.

    python -m pytest            # all tests

Each project explains its own commands in its README.

## Method

- **Change one thing at a time**, and every experiment has a **control**: the same training run without the change being tested.
- **Scores are measured on fresh samples**, never on those used to pick a setting.
- **Diagnose before fixing**: look at the failures, then measure what the network does at the moment of the error.
- **Every experiment has its own sheet** in the experiment log (*Carnet* page of the lab, file `ecriture/carnet.json`): question, method, control, numbers and conclusion, failures included.

## Folders

    ecriture/        pen handwriting network, joined-up letters, and the lab website (ecriture/site/)
    morpion/         drawn reasoning: engine, baseline, drawing stages, metrics
    reports/         literature review on drawn reasoning and AI faithfulness
    research_notes/  notes behind that review, source by source
    demo/            live demo: the same Python code, run in the browser (published on GitHub Pages)
    docs/            log book and README images
    tests/           tests

## License

The code is under the [MIT license](LICENSE). Exception: the joined-up letter networks (`ecriture/modeles/liaisons_*.npz`)
and the sentence-cutting settings (`decoupe.json`, `largeurs.json`) are learned from BRUSH, which is for non-commercial use only, so they are under CC BY-NC 4.0.
Datasets keep their own licenses; they are downloaded, not redistributed here.

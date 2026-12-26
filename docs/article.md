# A handwriting network in pure NumPy, scored against 60 real people

[Français](article.fr.md)

![The network writing "neural-handwriting"](images/neural-handwriting.gif)

**[Try it in your browser](https://lonnysakalese.github.io/neural-handwriting/)** · [Code and experiment log](https://github.com/LonnySakalese/neural-handwriting)

I wanted to understand handwriting generation from the inside, so I built it from scratch: a small recurrent network that
writes with a pen, one point at a time, in the style of one person. No PyTorch for this part, no pretrained model: NumPy,
backpropagation written by hand, and a plain CPU.

This post is mostly about measurement. Getting the network to draw letters was the easy part. Knowing whether it writes
*well*, and not fooling myself about it, took most of the work.

## The setup

The data is [UJI Pen Characters](https://archive.ics.uci.edu/dataset/217/uji+pen+characters): 60 people writing letters,
digits and signs with a stylus, two times each, with the full pen trajectory. Everyone is brought to the same scale and
placed on the same baseline, then every gesture is cut into small regular steps.

The model follows Graves (2013): an LSTM (160 units) that outputs a mixture of 10 Gaussians for the next pen movement, plus
the probability of lifting the pen or stopping. There are four of them (lowercase, uppercase, digits, punctuation), about
158,000 parameters each. At every step the network also receives where it is in the letter: ink already drawn, strokes
started, peaks and dips passed. It writes in the style of one person of the dataset.

There is also a **controller**: hand-written code that puts the pen back down at the right place and makes the network redo
obvious failures. It makes the output look better, which is exactly why **the official score never uses it**. Every number
below is the network alone.

## Who decides what "legible" means

Two independent judges read every sample: a shape classifier (the *reader*) and a nearest-neighbour judge on the gesture
itself. A sample fails only if both reject it. Scores are always measured on fresh samples, never on the ones used to pick a
training round, and each experiment has a control: the same run without the change.

## The failures were not about shapes

My first diagnosis was wrong in an interesting way. The strokes themselves were fine. The network failed on *organisation*:
when to lift the pen, where to put it back down, when to stop. An H with the crossbar floating outside, an X that never
crosses.

So I weighted those key moments five times more in the loss. Against a control trained for just as long, that gained 3 to
10 points depending on the network (uppercase went from 86.8% to 97.5%, H from 36% to 96%). Weighting them ten times more
did nothing extra: the problem left was no longer about key moments.

## Self-training, and how it drifts

To pass on a style (a closed `o`, a proper `8`), I let the network write, kept the samples that the judges accepted and that
respected a simple shape hint, and trained on them. The closed `o` went from 93 to 270 matching samples out of 300.

The first version drifted. The judges tolerate a bit more at each selection, the network trains on that, and amplifies it:
the `7` got three times wider than real ones. It is the classic self-training trap, the same family as reward hacking. A
guard rail on the shape fixed it.

## The 8

The `8` was the hardest character: 53% at first. My intuition was that it loops straight away instead of crossing in the
middle, and the measurements agreed: failed 8s do not come back to the centre after the first half-arc; they run along the
left edge and become a 6 or a 0.

Two things did not work, and the log keeps them. Mixing the styles of 11 people blurred the most delicate moment. Weighting
the turns in the loss *tripled* the targeted error: by the time the curve changes direction, the decision was already made.
Self-training with a guard rail brought the 8 to 94%. The real limit is structural: the network does not know where it
started, so it cannot know where to cross.

## Is 98.3% good?

The network alone is read 98.3% of the time on average over 80 characters. That number means nothing without a reference,
so I gave the same judges the real handwriting of all 60 people, each scored by judges that had never seen that person.

They read only **93.5%** of real people. The judges are the ones making mistakes: they confuse W/w, O/o, Z/z. So real people
became the reference: a character is **at human level** if the network is read at least as well as humans are.

| | At human level | Network alone | Real people, same judges |
|---|---|---|---|
| Lowercase | 26 / 26 | 99.6% | 94.0% |
| Uppercase | 21 / 26 | 97.5% | 88.8% |
| Digits | 9 / 10 | 98.6% | 96.9% |
| Punctuation | 13 / 18 | 97.6% | 97.6% |
| **Total** | **69 / 80** | **98.3%** | **93.5%** |

I am careful not to say "more legible than humans". The network always writes the same regular style, the one the gesture
judge is built on, and the judges have seen the real letters of the person it imitates. It measures legibility, not how
human it looks.

## What the judges cannot see

Once I put the network in a demo, the first thing I typed was `Hello world!`, and the dot of the `!` fell below the line.
Yet the `!` scored 99.5%.

The judges read each character alone, never its place on the line. And the network was faithfully copying a habit of the
person it imitates: that person draws the bar of the `!` down to the line and puts the dot underneath (lowest point at
−0.40 x-heights, against −0.18 for the 60 people). Capitals and digits also floated above the line.

The fix belongs to the layout, not to the drawing: each character is set on the line as one block, and `!` `?` are scaled
to the height of a capital. The shapes stay the network's. I also lowered the sampling temperature, as Graves does, and
checked it with the judges before adopting it: 99.1% instead of 98.3%. The official score stays at the old setting, so that
it remains comparable with everything before.

Then I measured the whole page against the same 60 people: how regular the baseline, the size of small letters and the
slant are. My first version said the slant was the network's weak point. It was my measure that was wrong: it mixed all
tall letters together, and a `b` does not lean like an `l`. Compared letter by letter, with the same number of examples, the
network is at human level on all three at the page setting (at the official setting, the baseline is slightly
less regular than the median person).

## Running the real code in a browser

The demo does not reimplement anything in JavaScript. The browser downloads Python and NumPy through
[Pyodide](https://pyodide.org), the same Python files as the repo, and 2 MB of weights. About 12 MB the first time; then a
sentence takes a second or two, and nothing leaves your machine.

## What I took away

- **Measure the measure.** Twice, the problem was the judge or my metric, not the network.
- **Keep the failures.** The weighting that tripled an error taught me more than most of the successes.
- **Separate the model from the help.** A hand-written controller makes a demo look great and a score meaningless.

The [experiment log](https://github.com/LonnySakalese/neural-handwriting) has one sheet per experiment: question, method,
control, numbers and conclusion, failures included. The repo also holds a second, more open-ended project: a gomoku AI
that must decide by looking only at its own drawing, to test whether a drawn "reasoning" really shows what decides the move.

Feedback is very welcome, especially on the evaluation: how would you judge a whole page of handwriting?

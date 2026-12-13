# ConceptEye

![pic](pic.png)


An eye that flies through a frozen language model's concepts.

The original geometric neuron (the Perception Lab `ecg.json` loop) was a homeostatic coupler setting
the square size of a checkerboard, four taps reading the picture, and the reading fed back. It beat
every 59 ticks. ConceptEye keeps that loop **unchanged** and swaps the checkerboard for Qwen3-1.7B's
concept space. The square size becomes the eye's **aperture**: how many things it takes in at once,
from one individual (*banana*) to a neighbourhood (*the fruits*) to everything (blind). Whatever the
eye sees is written back into Qwen, and Qwen is asked two questions: *what kind of thing is this?*
and *what is this?*

Nobody tells the eye that apples and peaches belong together. It sees unlabeled vectors.

## How it works

| Original loop (`origin/`, byte for byte) | ConceptEye |
|---|---|
| Coupler output u sets square size q = int(5 + 50u) | the same |
| Checkerboard of that square size | A Gaussian view around the eye's centre holding n(q) things: 1 at q < 5, the whole memory at q = 63, N^(x²) between (x = (q − 5)/58). Blind at q ≥ 64 |
| Four splitter taps, each a pixel 0..1 | Four taps of the view: **focus** (largest weight), **coherence** (1 − spread), **anchor** (the view's mean projected on the cue), **cue share** |
| Sum of taps back to the coupler, 4-tick pipeline | the same |
| — | Between ticks the centre slides toward the view's mean (mean shift) and is pulled gently back to the cue |

What Qwen "sees" is the view written as hidden states: the weighted average of the items' states at
the embedding and blocks 0–12, put into the slot of the word *thing* in "Item: thing". That write-back
is Gate 3 of [RakeisuusClaude](https://github.com/anttiluode/RakeisuusClaude), where a family's
average made Qwen name the family for 7 of 8 families and one member alone did it for 2 of 8.

The original loop mostly hovers at a middle square size, and once a beat it blinks: up to blind, then
down to the finest view, then back. In the eye, the hover is the neighbourhood and the blink is a look
at the individual.

## The first test (`run.py`)

- **Memory:** 4 members of each of 16 families (64 items, unlabeled).
- **New members:** the 2 remaining members of each of those families (32 cues). This is the banana test: has
  the eye seen enough apples, peaches and pears to show Qwen *fruit* when it looks at banana?
- **Strangers:** 2 members each of 4 families the eye has never met (8 cues). What happens when nothing
  in memory fits?

Every view is scored by what Qwen says, calibrated against the untouched slot:

- **kind:** Qwen picks the cue's family among 20 family names (chance 5%).
- **name:** Qwen picks the cue itself among all 120 words.
- **purity:** the share of the view on the cue's family (geometry only, no Qwen).

Compared with views that do not fly: **cue alone**, **nearest neighbour**, **4 nearest + cue**, **all
memory**, and an **oracle family** average that uses the labels. Controls for the loop: the eye's own q
sequence **shuffled**, held **fixed** at its median, and **replayed** from another cue's flight.

How to read it:
- Kind, eye vs 4 nearest + cue: does the moving, pulsing aperture beat a plain local average?
- Name, eye vs cue alone: does the blink give the individual back?
- **Both:** one autonomous flight that shows Qwen the kind while hovering and the individual on the
  blink. A fixed view can give only one of the two.
- Eye vs replayed q: does the loop listen to what it sees, or is it a clock? The archived loop is close
  to a fixed oscillator, so replayed q may do just as well. That would mean the useful part is the
  aperture rule (n things, width adapting to how crowded the spot is), not the loop's timing.
- Strangers: does borrowing from memory mislead Qwen when nothing fits?

Fixed before any Qwen run: the breadth ramp, the mean-shift and spring rates (0.3, 0.1), the reading
block (8), 240 ticks, and the seed. The ramp was chosen on synthetic clusters so that the eye's hover
holds a neighbourhood instead of everything.

## Run it

PowerShell, with a CUDA PyTorch environment:

```powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/ConceptEye.git
cd ConceptEye
python3.13 -m pip install -r requirements.txt
python3.13 harvest.py            # about a minute: every word's hidden states -> runs\harvest.npz
python3.13 run.py                # a few minutes: flights, controls, Qwen's answers
python3.13 -m http.server        # then open http://localhost:8000 and watch the eye fly
```

`python3.13 run.py --no-qwen` gives the geometry in seconds on CPU. Offline checks with a tiny random
Qwen: `python3.13 -m unittest -v`.

Push `runs/report.md`, `runs/report.json` and `runs/flight.json` (the harvest stays local). With
GitHub Pages turned on for the repository, `index.html` then shows the flights online.

## What is known and what is not

Every part has a known relative:
- **Mean shift** (Fukunaga and Hostetler, 1975), which slides to where the data is densest.
- **Adaptive-bandwidth kernels**, whose width follows how crowded the spot is.
- **Glimpse networks**, a moving foveated window over an image (Mnih et al., 2014).
- **Activation patching and averaging** in language models. The write-back with an open question is a
  **Patchscope** (Ghandeharioun et al., 2024; SelfIE, Chen et al., 2024 is similar): put a hidden state
  into an inspection prompt and let the model say what it is. The J-lens is its linear cousin.

What has not been tried, as far as we know, is the combination: the archived geometric neuron
choosing the zoom of a window over a frozen model's concept space, with the model itself saying what
the window holds. Whether it is better than a plain local average is exactly what the first test
measures.

## First results (Dec 13, Qwen3-1.7B, [runs/report.md](runs/report.md))

Two scoring bugs, found by Neon after this run and fixed since: the calibration baseline asked the plain
slot the literal words "kind" and "name" instead of the two questions, and "animal" counted as a name
for mammals (so a cod read as *animal* scored as mammal). Re-run `run.py` (no new harvest needed)
before trusting the kind and name columns below. Purity and the clock finding do not depend on them.

16 of the 20 families had enough single-token members, so the test ran with 48 remembered items from 12
families, 24 new members and 8 strangers.

| New members | Kind | Name | Purity |
|---|---:|---:|---:|
| Cue alone | 0.88 | 1.00 | – |
| 4 nearest + cue | 0.88 | 0.17 | 0.84 |
| Oracle family | 0.92 | 0.00 | 1.00 |
| Eye | 0.73 | 0.85 | 0.23 |
| Eye, q replayed from another cue | 0.73 | 0.85 | 0.23 |

- **The loop is a clock.** Replayed and shuffled zoom sequences give the same numbers; five of six
  recorded flights have identical q at every tick. The archived coupler does not listen to what it sees.
- **No room to help.** The cue alone already gives Qwen both the kind and the name (0.88 and 1.00; 1.00
  and 1.00 for strangers). Qwen knows what a potato is.
- **The eye's hover is blurrier than a plain local average** (purity 0.23 vs 0.84): about 8 things in
  view at block 8, mostly outside the family, held together by the cue's 35% weight.
- **What Qwen says unprompted climbs one level.** Asked the kind of a blended view, its top word is often
  the level above the family (vegetable views: *plant*; drinks: *liquid*; clothing and buildings:
  *object*). Asked the name, it often gives the family (*tool*, *vegetable*) instead of the item.

## Files

- `eye.py`: the aperture, the four taps, the loop and the controls (NumPy; no labels)
- `qwen.py`: reading and writing Qwen's hidden states, and the two questions
- `harvest.py`: hidden states for every word
- `run.py`: the first test and the viewer data
- `index.html`: the viewer
- `words.py`: 20 families of single-token words (labels are used only for scoring and for the oracle)
- `origin/`: the original loop, copied unchanged from GeometricNeuronOriginReview via PulsatingConceptHead

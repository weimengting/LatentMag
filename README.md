# micro-motion-3d

**Magnify tiny facial motions in 3D face sequences without magnifying the scan jitter.**

![CoMA demo](coma_demo.gif)

*Real motion from the CoMA dataset, first 12 frames of each sequence, people the network has never seen. Left to right: input,
plain frame-difference magnification, this method, and what the same person does later in the sequence. The motion is drawn on
the **average face** of all 12 people, so no participant is shown. These are four expressions that have already started within 12
frames, each from the person with the median score; [all twelve](#results-on-coma) are shown below.*

**Paper:** [LatentMag: Self-Supervised 3D Magnification for Micro Expressions via Latent Extrapolation](https://ieeexplore.ieee.org/abstract/document/11278708),
IEEE Transactions on Affective Computing, 2026. This repository addresses the same problem with a **different, newer method**. It is
not the implementation of the paper and does not reproduce its numbers. If you use it, please [cite the paper](#citation).

## Why

Micro-expressions move the skin by a millimetre or two. In registered 3D scans, the error of the registration is often
just as large and changes in every frame. Subtracting two frames and scaling the difference magnifies both.

Expression motion is continuous over time, registration jitter is not. So this method looks at the **whole sequence**,
separates the motion from the jitter first, and only then magnifies:

`output = clean neutral face + alpha * recovered motion`

**Training needs no expression labels.** Frames of real sequences are put in random order, which destroys their own
motion but keeps their real jitter. Known, randomly generated smooth motions are added, and a small network
(3.5 M parameters, face map + time) learns to recover them.

Tested on 4DME and on CoMA, always on people that were not in the training set.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q
bash run_demo.sh                 # synthetic data: generate, pack, clean, train, draw
```

The synthetic demo needs no dataset and takes about 25 minutes on a 2-core CPU. Left to right: jittery input, frame-difference
magnification, this method, ground truth, for people not seen in training:

![synthetic demo](demo.gif)

Your own data: `ROOT/<subject>/<sequence>/*.obj`, the same topology in every mesh, faces upright (y up, z to the front),
frame order = file name order, at least 8 frames per sequence.

```bash
python pack.py ROOT packed                 # look at packed/preview.png
python clean.py packed clean               # pose, scale, failed frames
python check_jitter.py clean               # is there any motion above the jitter?
python train.py clean                      # 12000 steps: about 55 min and 10.5 GB on an RTX 4080 SUPER
python evaluate.py clean                   # tests A and B below
python view.py clean --n 6                 # ranking, figure and GIFs of the clearest sequences
python magnify.py clean --seq NAME --alpha 8      # OBJ files
```

## Results on 4DME

55 sequences of subjects that were not used in training (S08, S09, S10, S12, S13, S14, S16, S17), 194 training sequences.

**A. Known truth.** Facial-action motions (brow raise, frown, smile, ..., different from the random training motions) added
to the shuffled real sequences. Median of `|estimate - truth| / |truth|`; 0 is perfect, 1 equals no output at all.

| largest motion | two frames | best space-time filter\* | this method |
|---|---|---|---|
| about 1.6 mm | 3.30 | 1.05 | **0.29** |
| about 3.2 mm | 1.64 | 0.74 | **0.20** |
| about 6.4 mm | 0.82 | 0.45 | **0.17** |

\* best of nine filters, picked on this very test. Millimetres assume a half face height of 80 mm.

**B. Real motion, no truth available.** Motion that is significantly larger in the real frame order than in shuffled order
(p <= 0.05) was found in 18 of 55 sequences, against 8 for temporal filtering and about 3 expected by chance.
Estimates from odd and from even frames agree with correlation 0.29 (0.09 when shuffled); for filtering it is
0.22 (-0.06). **This second check shows no advantage over filtering.**

## Results on CoMA

CoMA has 12 people and 12 strong expressions. As in the paper, only the **first 18 frames** of every sequence are used
as input, with the same five subject splits; every person is tested by a network that never saw them. We used our own
registration of the scans (143 sequences).

The motion in these frames is much stronger than in 4DME, so training differs in two ways: smooth motion is removed from
the jitter examples (`--detrend 1.5`), and 70 % of the training motions are real displacement fields taken from the later
frames of the *training* people (`--motions`).

**A. Known truth**, same test as above, 143 sequences:

| largest motion | two frames | best filter | this method, new people | this method, training people |
|---|---|---|---|---|
| about 1.6 mm | 2.52 | 0.91 | **0.35** | 0.34 |
| about 3.2 mm | 1.30 | 0.58 | **0.23** | 0.22 |
| about 6.4 mm | 0.66 | 0.37 | **0.17** | 0.17 |

New and known people give nearly the same error, so there is no sign of overfitting to the 9 or 10 training people.
On 4DME, a network trained on only 10 people reached 0.31 / 0.20 / 0.15 on the eight test subjects (33 people: 0.29 / 0.20 / 0.17).

**C. Truth from the future.** Is the weak motion recovered from the first frames the expression that the same person makes
later on? Cosine similarity to that later expression, mean over 12 people. The reference shares no frames with the input,
so shared jitter cannot raise the score.

| input | two frames | best filter | this method | better for | p |
|---|---|---|---|---|---|
| first 6 frames | 0.12 | 0.14 | **0.21** | 10 of 12 people | 0.003 |
| first 9 frames | 0.25 | 0.27 | **0.33** | 10 of 12 | 0.012 |
| first 12 frames | 0.31 | 0.34 | **0.39** | 8 of 12 | 0.042 |
| first 18 frames | 0.45 | 0.49 | 0.52 | 8 of 12 | 0.077 |

p: Wilcoxon signed-rank test over people, not corrected for the four rows. The filter is the best of nine for each row.

All 12 expressions after 12 frames, each from the person with the median score, drawn on the average face. In about half of
them hardly any motion is recovered this early:

![all CoMA expressions](coma_all.png)

**Does it only know these 12 expressions?** We hid three expressions per split from training and scored only those
(36 sequences; their early frames were still used as jitter examples). For 6 / 9 / 12 / 18 frames the similarity was 0.20 / 0.29 / 0.34 / 0.51 when hidden, 0.20 / 0.30 / 0.36 / 0.52 when
they were in the training set, and 0.15 / 0.27 / 0.33 / 0.49 for the best filter. Hiding them costs little, but on this small
subset the lead over filtering is only visible for the first 6 frames.

**What did not improve:** picking the right one of the 12 expressions from the early motion. With 9 frames it is correct in
32 % of the cases against 30 % for the best filter (chance 8 %); no difference in this check was significant.

Reproduce it with `bash run_coma.sh ROOT`, where `ROOT/<subject>/<expression>/*.obj` are whole sequences registered to one topology.

## Limitations

- **Train on your own data.** The network trained on 4DME was worse than simple filtering on CoMA (similarity 0.11 / 0.23 / 0.30 / 0.42).
  `--detrend` and `--motions` were added after seeing that result; there was no separate validation set.
- In about two thirds of the 4DME sequences nothing was found above the jitter. Do not trust the magnified result there;
  `view.py` writes a p-value for every sequence to `ranking.csv`.
- What is found is *motion that is continuous in time*, not necessarily an expression. Blinks count, and so does slow
  registration drift, which was still visible on the cheek of one subject.
- Jaw drop and lip press are recovered worst (error 0.61 and 0.66 at 1.6 mm). In the synthetic demo the small model
  misses the jaw drop almost completely:

![maps](demo_maps.png)

- The motions of test A are hand-made. The handling of the face border was added after looking at results of test subjects.
  One training run. The reported model was trained for 7200 steps without and 5000 steps with the border handling;
  `train.py` uses the final setting from the start, so numbers will differ slightly.
- There is no evidence that this improves expression recognition. The check on CoMA above found no significant gain, and
  no classifier was trained.

## Files

| | |
|---|---|
| `core.py` | face map, random motions, network, inference |
| `pack.py`, `clean.py` | OBJ folders to arrays; robust alignment and removal of failed frames |
| `check_jitter.py` | shuffled-order test, works on any registered face sequences without training |
| `train.py`, `evaluate.py`, `view.py`, `magnify.py` | training, tests, figures, export |
| `run_coma.sh` | the whole CoMA experiment; uses `prep_early.py`, `make_fields.py`, `evaluate_later.py` (test C), `coma_tables.py`; figures: `coma_demo.py` |
| `make_demo.py`, `demo_gif.py`, `run_demo.sh` | synthetic data and the figures on this page |

No dataset and no weights trained on 4DME or CoMA are included. Both have to be requested from their authors: 4DME (Li et
al., *4DME: A Spontaneous 4D Micro-Expression Dataset With Multimodalities*, IEEE TAFFC) and CoMA (Ranjan et al.,
*Generating 3D Faces Using Convolutional Mesh Autoencoders*, ECCV 2018). Do not publish scans, or renderings that show
participants, without permission. `coma_demo.gif` and `coma_all.png` are derived from CoMA: they are for non-commercial research
only and are not covered by the MIT license of the code.

## Citation

```bibtex
@article{wei2026latentmag,
  title   = {LatentMag: Self-Supervised 3D Magnification for Micro Expressions via Latent Extrapolation},
  author  = {Wei, Mengting and Jiang, Xingxun and Chen, Haoyu and Li, Yante and Zhao, Guoying},
  journal = {IEEE Transactions on Affective Computing},
  volume  = {17},
  number  = {1},
  pages   = {942--959},
  year    = {2026},
  doi     = {10.1109/TAFFC.2025.3640826}
}
```

## License

MIT

# LatentMag

This repository provides an updated implementation of LatentMag for self-supervised 3D micro-expression magnification, associated with our paper:

**[LatentMag: Self-Supervised 3D Magnification for Micro Expressions via Latent Extrapolation](https://ieeexplore.ieee.org/abstract/document/11278708)**  
IEEE Transactions on Affective Computing (TAFFC), 2026.

**Note:** The current implementation adopts a newer method for the same task and does not reproduce the results reported in the paper.

![CoMA demo](coma_demo.gif)

*Real motion magnification on the CoMA dataset using the first 12 frames of each sequence. From left to right: input, frame-difference magnification, our method, and the expression observed later in the same sequence. All motions are visualized on the average face of the 12 subjects for anonymity. The four examples show expressions that have already started within the first 12 frames, each represented by the subject with the median score. [Results for all 12 expressions](#results-on-coma) are provided below.*

## Overview

Facial motions associated with micro-expressions are often as small as 1–2 mm, comparable to the registration errors in 3D face sequences. Directly magnifying the difference between two frames therefore amplifies not only facial motion but also registration jitter.

Our approach exploits the temporal continuity of facial motion to separate it from frame-dependent jitter across a sequence. Magnification is then applied to the recovered motion rather than the raw vertex displacements:

```text
output = clean neutral face + alpha * recovered motion
```

The network operates on spatial face maps and temporal information. To construct training samples, we shuffle the frames of real sequences to disrupt their original temporal motion while retaining real registration jitter. We then introduce known, randomly generated smooth motions and train the network to recover them. **No expression annotations are required for training.**

We evaluate the method on 4DME and CoMA using subject-independent splits.

## Getting Started

### 1. Installation

```bash
pip install -r requirements.txt
python -m pytest -q
```

### 2. Synthetic Demo

```bash
bash run_demo.sh
```

This script generates and preprocesses synthetic data, trains the network, and visualizes the results. The full demo takes approximately 25 minutes on a 2-core CPU.

![Synthetic demo](demo.gif)

*From left to right: input with jitter, frame-difference magnification, our method, and ground truth.*

![Motion recovery maps](demo_maps.png)

*Displacement magnitude maps for six synthetic facial motions. From top to bottom: direct frame differencing, our method, and ground truth. Our method suppresses noise outside the regions of motion but struggles to recover jaw drop.*

### 3. Run on Your Own Data

Prepare the registered OBJ sequences in the following structure:

```text
ROOT/
├── subject_01/
│   ├── sequence_01/
│   │   ├── 000.obj
│   │   ├── 001.obj
│   │   └── ...
│   └── sequence_02/
│       └── ...
└── subject_02/
    └── ...
```

The input sequences must satisfy the following requirements:

- All meshes share the same topology.
- Faces are upright, with the y-axis pointing upwards and the z-axis pointing forwards.
- Mesh filenames follow the temporal order of the sequence.
- Each sequence contains at least 8 frames.

**Data preparation**

```bash
python pack.py ROOT packed
python clean.py packed clean
python check_jitter.py clean
```

`pack.py` converts OBJ sequences into arrays and saves a preview to `packed/preview.png`. `clean.py` aligns the meshes, normalizes scale, and removes failed frames. `check_jitter.py` checks whether the input sequences contain temporally coherent motion distinguishable from registration jitter.

**Training and evaluation**

```bash
python train.py clean
python evaluate.py clean
```

Training takes approximately 55 minutes for 12,000 steps on an RTX 4080 SUPER, with 10.5 GB of GPU memory usage. The evaluation script performs Tests A and B described below.

**Visualization and export**

```bash
python view.py clean --n 6
python magnify.py clean --seq NAME --alpha 8
```

`view.py` ranks the sequences and generates figures and GIFs for the six clearest examples. `magnify.py` exports the magnified sequence as OBJ files, where `NAME` specifies the sequence and `--alpha` controls the magnification factor.

## Results on 4DME

We use 194 sequences for training and 55 sequences from eight held-out subjects (S08, S09, S10, S12, S13, S14, S16, and S17) for testing.

### Test A: Motion Recovery with Known Ground Truth

We add predefined facial motions (e.g., brow raise, frown, and smile) to shuffled real sequences. These motions differ from the random motions used during training.

We report the median relative error, `|estimate - ground truth| / |ground truth|`, where 0 indicates perfect recovery and 1 corresponds to a zero-motion estimate.

| Peak motion magnitude | Frame difference | Best space–time filter* | Ours |
|---|---:|---:|---:|
| ~1.6 mm | 3.30 | 1.05 | **0.29** |
| ~3.2 mm | 1.64 | 0.74 | **0.20** |
| ~6.4 mm | 0.82 | 0.45 | **0.17** |

*The filter is selected from nine candidates based on performance on this test set. Motion magnitudes are estimated assuming a half-face height of 80 mm.*

### Test B: Motion Recovery on Real Sequences

Since ground-truth motion is unavailable for real sequences, we perform two complementary evaluations:

1. **Temporal coherence.** 

   We compare motion recovered from the original frame order with motion recovered from shuffled sequences. Significant motion (p ≤ 0.05) is detected in 18 of 55 sequences using our method and in 8 using temporal filtering, compared with approximately 3 expected by chance.

2. **Consistency across frames.** 

   The correlation between motion estimates from odd and even frames is 0.29 for our method and 0.22 for temporal filtering. This evaluation does not demonstrate an advantage over temporal filtering.

## Results on CoMA

CoMA contains 12 subjects performing 12 facial expressions. Following the protocol used in LatentMag, we use only the first 18 frames of each sequence as input and adopt the same five subject splits. Each subject is evaluated using a network trained without that subject. Our experiments use 143 sequences registered using our own registration pipeline.

Compared with 4DME, CoMA contains larger facial motions. We modify the training procedure in two ways:

- Remove smooth motion from the jitter samples using `--detrend 1.5`.
- Use real displacement fields extracted from later frames of the training subjects for 70% of the training motions (`--motions`).

### Test A: Motion Recovery with Known Ground Truth

The evaluation follows the same protocol as Test A on 4DME, using 143 CoMA sequences.

| Peak motion magnitude | Frame difference | Best filter | Ours (held-out subjects) | Ours (training subjects) |
|---|---:|---:|---:|---:|
| ~1.6 mm | 2.52 | 0.91 | **0.35** | 0.34 |
| ~3.2 mm | 1.30 | 0.58 | **0.23** | 0.22 |
| ~6.4 mm | 0.66 | 0.37 | **0.17** | 0.17 |

The errors on training and held-out subjects are similar, suggesting that the method generalizes across identities under this evaluation protocol, despite using only nine or ten subjects for training in each split.

We observe a similar trend on 4DME: reducing the number of training subjects from 33 to 10 changes the errors on the eight test subjects from 0.29 / 0.20 / 0.17 to 0.31 / 0.20 / 0.15, respectively.

### Test C: Agreement with Subsequent Facial Motion

We further evaluate whether the subtle facial motion recovered from the initial frames is consistent with the expression performed by the same subject later in the sequence. We report the cosine similarity to the later expression, averaged over 12 subjects.

| Input | Frame difference | Best filter | Ours | Subjects improved |
|---|---:|---:|---:|---:|
| First 6 frames | 0.12 | 0.14 | **0.21** | 10/12 |
| First 9 frames | 0.25 | 0.27 | **0.33** | 10/12 |
| First 12 frames | 0.31 | 0.34 | **0.39** | 8/12 |
| First 18 frames | 0.45 | 0.49 | **0.52** | 8/12 |




![Results for all CoMA expressions](coma_all.png)

*Recovered motion for all 12 expressions using the first 12 frames. Each expression is represented by the subject with the median score and visualized on the average face. For approximately half of the expressions, little motion can be recovered at this early stage.*

### Generalization to Unseen Expressions

To investigate whether the network simply learns the 12 expressions in CoMA, we exclude three expressions per split from the training motions and evaluate only these expressions (36 sequences in total). Their early frames are still used as jitter samples.

| Input | Best filter | Ours (seen expressions) | Ours (held-out expressions) |
|---|---:|---:|---:|
| First 6 frames | 0.15 | 0.20 | 0.20 |
| First 9 frames | 0.27 | 0.30 | 0.29 |
| First 12 frames | 0.33 | 0.36 | 0.34 |
| First 18 frames | 0.49 | 0.52 | 0.51 |

Excluding these expressions results in only a small reduction in similarity. However, the improvement over temporal filtering is apparent mainly when using the first six frames on this subset.


### Reproducing the CoMA Experiments

```bash
bash run_coma.sh ROOT
```

Here, `ROOT/<subject>/<expression>/*.obj` contains the complete CoMA sequences registered to a common mesh topology.



## Repository Structure

| File | Description |
|---|---|
| `core.py` | Face-map representation, random motion generation, network, and inference |
| `pack.py`, `clean.py` | Data conversion, robust alignment, and removal of failed frames |
| `check_jitter.py` | Shuffled-frame evaluation for registered sequences, without training |
| `train.py`, `evaluate.py` | Network training and evaluation |
| `view.py`, `magnify.py` | Visualization and magnified OBJ export |
| `run_coma.sh` | Complete CoMA experiment using `prep_early.py`, `make_fields.py`, `evaluate_later.py` (Test C), and `coma_tables.py` |
| `coma_demo.py` | CoMA visualizations |
| `make_demo.py`, `demo_gif.py`, `run_demo.sh` | Synthetic demo and visualizations |

## Data and Pretrained Models

This repository does not include 4DME or CoMA data or models trained on either dataset. Please request access to the datasets from their respective authors:

- **4DME:** Li et al., *4DME: A Spontaneous 4D Micro-Expression Dataset With Multimodalities*, IEEE Transactions on Affective Computing.
- **CoMA:** Ranjan et al., *Generating 3D Faces Using Convolutional Mesh Autoencoders*, ECCV 2018.

## Citation

If you find this repository useful in your research, please cite:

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

# micro-motion-3d

**Magnify tiny facial motions in 3D face sequences without magnifying the scan jitter.**

![demo](demo.gif)

*Left to right: jittery input, plain frame-difference magnification, this method, ground truth. The faces and the
jitter are synthetic, and none of these people were seen in training. Reproduce it with `bash run_demo.sh`
(about 25 minutes on a 2-core CPU, no dataset needed).*

**Paper:** [LatentMag: Self-Supervised 3D Magnification for Micro Expressions via Latent Extrapolation](https://ieeexplore.ieee.org/abstract/document/11278708),
IEEE Transactions on Affective Computing, 2026. This repository addresses the same problem with a **different, newer method**. It is
not the implementation of the paper and does not reproduce its numbers. If you use it, please [cite the paper](#citation).

[中文说明](#中文说明)

## Why

Micro-expressions move the skin by a millimetre or two. In registered 3D scans, the error of the registration is often
just as large and changes in every frame. Subtracting two frames and scaling the difference magnifies both.

Expression motion is continuous over time, registration jitter is not. So this method looks at the **whole sequence**,
separates the motion from the jitter first, and only then magnifies:

`output = clean neutral face + alpha * recovered motion`

**Training needs no expression labels.** Frames of real sequences are put in random order, which destroys their own
motion but keeps their real jitter. Known, randomly generated smooth motions are added, and a small network
(3.5 M parameters, face map + time) learns to recover them.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q
bash run_demo.sh                 # synthetic data: generate, pack, clean, train, draw
```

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

## Limitations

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
- Whether magnification improves expression recognition has not been tested.

## Files

| | |
|---|---|
| `core.py` | face map, random motions, network, inference |
| `pack.py`, `clean.py` | OBJ folders to arrays; robust alignment and removal of failed frames |
| `check_jitter.py` | shuffled-order test, works on any registered face sequences without training |
| `train.py`, `evaluate.py`, `view.py`, `magnify.py` | training, tests, figures, export |
| `make_demo.py`, `demo_gif.py`, `run_demo.sh` | synthetic data and the figures on this page |

No dataset and no weights trained on 4DME are included. 4DME has to be requested from its authors (Li et al., *4DME: A
Spontaneous 4D Micro-Expression Dataset With Multimodalities*, IEEE TAFFC). Do not publish scans, or renderings that show
participants, without permission.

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

## 中文说明

**放大 3D 人脸序列中的微小动作，而不放大扫描抖动。**

相关论文：[LatentMag](https://ieeexplore.ieee.org/abstract/document/11278708)（IEEE TAFFC 2026）。本仓库针对同一问题，但使用的是另一种新方法，
不是论文的实现，也不复现论文中的数字。使用时请[引用论文](#citation)。

微表情的幅度只有一两毫米，和 3D 网格配准的误差差不多大，直接用两帧相减再放大，抖动也会一起放大。
表情动作随时间连续变化，配准抖动则每帧都不同。因此本方法读入整段序列，先分离出动作，再放大。

训练不需要表情标注：把真实序列的帧打乱顺序（动作被破坏，抖动保留），加入随机生成的已知动作，让网络学习还原。

- 没有数据集也能体验：`bash run_demo.sh`，2 核 CPU 约 25 分钟。上方动图就是这样生成的，人脸和抖动都是合成的。
- 用自己的数据：按 `受试者/序列/*.obj` 存放，依次运行上面 Quick start 里的命令。
- 4DME 上，注入约 1.6 mm 的已知动作时，误差为 0.29（最好的滤波为 1.05，1 相当于什么都没还原）。
- **局限：** 约三分之二的真实序列没有检出高于抖动的动作，这些结果不可信；检出的动作不一定是表情（例如眨眼）；
  是否有助于表情识别还没有验证。

## License

MIT

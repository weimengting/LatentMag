"""Pack registered OBJ sequences (all meshes with the same topology) into a few big files.

    python pack.py /path/to/registered packed

Expected layout: ROOT/<subject>/<sequence>/Mesh_*.obj, e.g. S01/S01_002/Mesh_0001.obj.
Subject folders such as S13_1 and S13_2 count as the same person S13. Faces should be upright: y up, z to the front.
Reads ROOT only; writes frames.npy, faces.npy, mask.npy, index.json, preview.png to the output folder.
"""
import argparse, json, os, re
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from core import read_obj, auto_mask


def verts(path):
    v = []
    with open(path) as h:
        for line in h:
            if line.startswith("v "):
                v.append(line.split()[1:4])
    return np.asarray(v, np.float32).reshape(-1, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root"); p.add_argument("out")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count()))
    p.add_argument("--head", type=int, default=10 ** 9, help="long sequences: keep the first HEAD frames ...")
    p.add_argument("--step", type=int, default=1, help="... and then only every STEP-th frame")
    p.add_argument("--limit", type=int, help="only the first LIMIT sequences, for a quick trial")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    seqs, times = [], []
    for s in sorted(d for d in root.iterdir() if d.is_dir()):
        for q in sorted(d for d in s.iterdir() if d.is_dir()):
            fs = sorted(q.glob("*.obj"))
            if fs:
                who, when = re.sub(r"_\d+$", "", s.name), [t for t in range(len(fs)) if t < a.head or (t - a.head) % a.step == 0]
                name = q.name if q.name.startswith(who + "_") else who + "_" + q.name
                seqs.append((who, name, [fs[t] for t in when])); times.append(when)
    seqs = seqs[:a.limit]
    if not seqs:
        raise SystemExit(f"no <subject>/<sequence>/*.obj under {root}")
    files = [f for _, _, fs in seqs for f in fs]
    V0, faces = read_obj(files[0])
    if not len(faces):
        raise SystemExit(f"{files[0]} has no faces")
    n = len(V0)
    print(f"{len({s for s, _, _ in seqs})} subjects, {len(seqs)} sequences, {len(files)} meshes, {n} vertices, "
          f"{len(files) * n * 12 / 1e9:.2f} GB")
    out.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(out / "frames.npy", "w+", np.float32, (len(files), n, 3))
    bad, mean = [], np.zeros((n, 3))
    with Pool(a.workers) as pool:
        for i, v in enumerate(pool.imap(verts, map(str, files), chunksize=4)):
            if len(v) != n or not np.isfinite(v).all():
                bad.append(i)
            else:
                X[i] = v
                mean += v
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(files)}", flush=True)
    for i in bad:
        print("skipped (vertex count or NaN):", files[i])
    if len(bad) == len(files):
        raise SystemExit("no usable mesh")
    mean /= len(files) - len(bad)
    # one global shift + scale for all meshes: half face height = 1. Shapes and motion are untouched.
    lo, hi = mean.min(0), mean.max(0)
    center, scale = (lo + hi) / 2, float((hi[1] - lo[1]) / 2)
    for i in range(0, len(files), 64):
        X[i:i + 64] = (X[i:i + 64] - center) / scale
    mean = (mean - center) / scale
    mask = auto_mask(mean)
    index, i, badset = [], 0, set(bad)
    for (s, q, fs), when in zip(seqs, times):
        index.append(dict(subject=s, name=q, frames=[i + j for j in range(len(fs)) if i + j not in badset],
                          time=[t for j, t in enumerate(when) if i + j not in badset]))
        i += len(fs)
    # head pose left over between frames of a sequence would be magnified like an expression
    drift, motion = [], []
    for q in index:
        if len(q["frames"]) > 1:
            d = X[q["frames"][-1]] - X[q["frames"][0]]
            drift.append(np.linalg.norm(d[~mask].mean(0)))
            motion.append(np.linalg.norm(d[mask], axis=1).mean())
    X.flush()
    np.save(out / "faces.npy", faces)
    np.save(out / "mask.npy", mask)
    json.dump(dict(center=center.tolist(), scale=scale, sequences=index), open(out / "index.json", "w"))
    L = [len(q["frames"]) for q in index]
    print(f"frames per sequence: min {min(L)}, median {int(np.median(L))}, max {max(L)}")
    print(f"extent x/y/z of the mean face (half height = 1): {np.round(np.ptp(mean, axis=0), 2)}")
    if drift:
        print(f"first->last frame: face motion {np.mean(motion):.4f}, common drift of the outer area {np.mean(drift):.4f}"
              + ("   (clean.py removes this)"))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 5))
        ax.scatter(mean[:, 0], mean[:, 1], c=np.where(mask, "tab:orange", "tab:gray"), s=1)
        ax.set_aspect("equal"); ax.set_title("orange = face region (upright?)")
        fig.savefig(out / "preview.png", dpi=120)
        print("check", out / "preview.png")
    except ImportError:
        print("matplotlib not installed: no preview.png")


if __name__ == "__main__":
    main()

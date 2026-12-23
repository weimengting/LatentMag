"""python demo_gif.py demo_data clean --net results/motion.pt      -> demo.gif, demo_maps.png
Held-out synthetic people: input, naive magnification (frame difference), this method, and the truth."""
import argparse
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from clean import fit
from core import load_seqs, load_net, clean_motion

p = argparse.ArgumentParser()
p.add_argument("raw"); p.add_argument("clean"); p.add_argument("--net", default="results/motion.pt")
p.add_argument("--show", nargs="+", default=["smile", "brow-raise", "frown"]); p.add_argument("--alpha", type=float, default=5)
p.add_argument("--out", default=".")
a = p.parse_args()
net, fm, c = load_net(a.net, "cuda" if torch.cuda.is_available() else "cpu")
A, S, mean, faces, _ = load_seqs(a.clean)
truth = np.load(Path(a.raw) / "truth.npz")
S = [s for s in S if s["subject"] in c["test"]]


def shade(V):
    n = np.zeros_like(V); f = np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])
    for k in range(3):
        np.add.at(n, faces[:, k], f)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n *= np.sign(n[:, 2].mean())
    return np.clip(n @ np.array([.38, .42, .82]), 0, 1)


def load(s):
    X, M = np.asarray(A[s["frames"]]), truth[s["name"]]
    if len(X) < len(M):                                      # the failed frame was dropped by clean.py
        M = np.delete(M, len(M) // 3, 0)
    ours, base = (z.cpu().numpy() for z in clean_motion(net, fm, X))
    N = truth[s["name"] + "/neutral"]
    q, R, t = fit(N, base)
    return X, ours, base, q * M @ R


rows = [next(s for s in S if s["name"].endswith("_" + n)) for n in a.show]
data = [load(s) for s in rows]
T = min(len(d[0]) for d in data)
cols = ["input", f"frame difference x{a.alpha:.0f}", f"this method x{a.alpha:.0f}", f"truth x{a.alpha:.0f}"]
fig, ax = plt.subplots(len(rows), 4, figsize=(8.4, 2.45 * len(rows) + .3), squeeze=False, facecolor="white", dpi=95)
frames = []
for t in range(T):
    for r, (X, ours, base, M) in enumerate(data):
        for k, V in enumerate((X[t], X[0] + a.alpha * (X[t] - X[0]), base + a.alpha * ours[t], base + a.alpha * M[t])):
            q = ax[r, k]; q.clear(); q.axis("off"); q.set_aspect("equal"); q.set_xlim(-1.0, 1.0); q.set_ylim(-1.2, 1.08)
            q.tripcolor(V[:, 0], V[:, 1], faces, shade(V), shading="gouraud", cmap="gray", vmin=.05, vmax=1.02)
            if r == 0: q.set_title(cols[k], fontsize=11, fontweight="bold" if k == 2 else "normal")
        ax[r, 0].text(-1.12, 0, a.show[r].replace("-", " "), rotation=90, va="center", ha="center", fontsize=10)
    fig.subplots_adjust(.04, .01, .995, .94, .02, .03)
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).quantize(64, dither=Image.Dither.NONE))
frames[0].save(Path(a.out) / "demo.gif", save_all=True, append_images=frames[1:], duration=130, loop=0, optimize=False)
plt.close(fig)

# displacement maps at the true apex for every motion type among the held-out people
ap = [s for s in S if not s["name"].endswith("still")]
fig, ax = plt.subplots(3, len(ap), figsize=(1.95 * len(ap), 6.6), squeeze=False)
err = []
for r, s in enumerate(ap):
    X, ours, base, M = load(s)
    k = np.linalg.norm(M, axis=-1).max(1).argmax()
    D = [X[k] - X[0], ours[k], M[k] - M[0]]
    err.append([np.linalg.norm(d - D[2]) / np.linalg.norm(D[2]) for d in D[:2]])
    for q, d in enumerate(D):
        h = ax[q, r].tripcolor(mean[:, 0], mean[:, 1], faces, np.linalg.norm(d, axis=1), shading="gouraud", cmap="viridis", vmin=0, vmax=.03)
        ax[q, r].set_aspect("equal"); ax[q, r].axis("off")
    ax[0, r].set_title(s["name"].split("_")[-1].replace("-", " "), fontsize=10)
for q, n in enumerate(("frame difference", "this method", "truth")):
    ax[q, 0].text(-1.05, 0, n, rotation=90, va="center", ha="center", fontsize=10)
fig.subplots_adjust(.04, .12, .995, .95, .02, .03)
fig.colorbar(h, cax=fig.add_axes([.3, .085, .4, .014]), orientation="horizontal").set_label("displacement (half face height = 1)", fontsize=9)
fig.savefig(Path(a.out) / "demo_maps.png", dpi=90, facecolor="white")
e = np.array(err)
print("relative error, frame difference / this method:", {s["name"]: (round(float(x), 2), round(float(y), 2)) for s, (x, y) in zip(ap, e)})
print("median", np.round(np.median(e, 0), 2))

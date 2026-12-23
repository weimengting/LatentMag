"""python view.py clean --net results/motion.pt [--n 5] [--all]
Ranks sequences by how clearly their motion exceeds shuffled order, then draws the clearest ones
(results/magnified.png) and an input / magnified animation of each (results/gif/*.gif)."""
import argparse
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from core import load_seqs, load_net, clean_motion, split

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("--net", default="results/motion.pt"); p.add_argument("--n", type=int, default=5)
p.add_argument("--all", action="store_true", help="also sequences of training subjects")
p.add_argument("--shuffles", type=int, default=39); p.add_argument("--peak", type=float, default=.12, help="largest displacement after magnification")
p.add_argument("--max_alpha", type=float, default=15); p.add_argument("--out", default="results")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
net, fm, c = load_net(a.net, dev)
A, S, mean, faces, mask = load_seqs(a.data)
if not a.all:
    S = [s for s in S if s["subject"] in (c.get("test") or split(S))]
ins = fm.core_v > .5; mask = ins.cpu().numpy()
rng = np.random.default_rng(0)
stat = lambda X: clean_motion(net, fm, X)[0][:, ins].norm(dim=-1).mean(1).max().item()
rank = []
for s in S:
    X = torch.tensor(np.asarray(A[s["frames"]]), device=dev)
    t, n = stat(X), [stat(X[torch.as_tensor(rng.permutation(len(X)), device=dev)]) for _ in range(a.shuffles)]
    rank.append((sum(v >= t for v in n), -t / np.mean(n), s))
rank.sort(key=lambda r: r[:2])
out = Path(a.out); (out / "gif").mkdir(parents=True, exist_ok=True)
with open(out / "ranking.csv", "w") as h:
    h.write("sequence,p_value,ratio_to_shuffled\n")
    h.writelines(f"{s['name']},{(k + 1) / (a.shuffles + 1):.3f},{-q:.2f}\n" for k, q, s in rank)


def shade(V):
    n = np.zeros_like(V); f = np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])
    for k in range(3):
        np.add.at(n, faces[:, k], f)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n *= np.sign(n[:, 2].mean())
    return np.clip(n @ np.array([.35, .45, .82]), 0, 1)


def draw(ax, V, col, **k):
    ax.clear(); ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.1, 1.1)
    return ax.tripcolor(V[:, 0], V[:, 1], faces, col, shading="gouraud", **k)


n = min(a.n, len(rank))
fig, ax = plt.subplots(n, 5, figsize=(12.5, 2.6 * n), squeeze=False)
for r, (k, q, s) in enumerate(rank[:n]):
    X = np.asarray(A[s["frames"]])
    M, base = (z.cpu().numpy() for z in clean_motion(net, fm, X))
    apex = int(np.linalg.norm(M[:, mask], axis=-1).mean(1).argmax())
    big = np.linalg.norm(M, axis=-1).max()
    al = min(a.max_alpha, a.peak / big)
    print(f"{s['name']}: p={(k + 1) / (a.shuffles + 1):.3f}, largest motion {big:.4f} (about {big * 80:.1f} mm), apex frame {apex}/{len(X)}, alpha {al:.1f}", flush=True)
    G = dict(cmap="gray", vmin=.1, vmax=1.05, rasterized=True)
    draw(ax[r, 0], base, shade(base), **G); draw(ax[r, 1], base + al * M[apex], shade(base + al * M[apex]), **G)
    for col, D in ((2, X[apex] - X[0]), (3, M[apex])):
        h = draw(ax[r, col], mean, np.linalg.norm(D, axis=1), cmap="viridis", vmin=0, vmax=.02 if col == 2 else big, rasterized=True)
    j = np.random.default_rng(1).permutation(len(mean))[:450]
    draw(ax[r, 4], base, shade(base), **G)
    ax[r, 4].quiver(base[j, 0], base[j, 1], al * M[apex][j, 0], al * M[apex][j, 1], color="r", angles="xy", scale_units="xy", scale=1, width=.005)
    for q_, t in enumerate(("clean neutral", f"magnified x{al:.0f}", "input: two-frame difference", "recovered motion", "direction (magnified)")):
        ax[r, q_].set_title(t, fontsize=9)
    ax[r, 0].text(-1.25, 0, s["name"], rotation=90, va="center", fontsize=8)
    F, (f0, f1) = plt.subplots(1, 2, figsize=(6, 3.1)); im = []
    for t in range(len(X)):
        draw(f0, X[t], shade(X[t]), **G); f0.set_title("input", fontsize=9)
        V = base + al * M[t]; draw(f1, V, shade(V), **G); f1.set_title(f"magnified x{al:.0f}", fontsize=9)
        F.canvas.draw(); im.append(Image.fromarray(np.asarray(F.canvas.buffer_rgba())[..., :3].copy()))
    im[0].save(out / "gif" / f"{s['name']}.gif", save_all=True, append_images=im[1:] + [im[-1]] * 4, duration=110, loop=0)
    plt.close(F)
fig.tight_layout()
fig.savefig(out / "magnified.png", dpi=80)
print("sequences with p<=0.05:", sum((k + 1) / (a.shuffles + 1) <= .05 for k, *_ in rank), "/", len(rank))

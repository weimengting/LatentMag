"""python coma_demo.py FULL EARLY --nets fold_1.pt ... --later later_coma.json --show high_smile lips_up      -> GIF
python coma_demo.py FULL EARLY --nets fold_1.pt ... --later later_coma.json --sheet                       -> all expressions, last frame

Motion: real CoMA sequences of people the network has never seen. Face: the AVERAGE of all people in the data, so that
no participant is shown. For every expression the person with the MEDIAN score of test C is drawn, not the best one."""
import argparse, json
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from clean import align
from core import load_seqs, load_net, clean_motion
from evaluate_later import reference

p = argparse.ArgumentParser()
p.add_argument("full"); p.add_argument("early"); p.add_argument("--nets", nargs="+", required=True); p.add_argument("--later", required=True)
p.add_argument("--show", nargs="+"); p.add_argument("--K", type=int, default=12); p.add_argument("--alpha", type=float, default=4)
p.add_argument("--out", default="results/coma_demo"); p.add_argument("--dpi", type=int, default=100); p.add_argument("--sheet", action="store_true")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
nets = [load_net(n, dev) for n in a.nets]
E, S, _, faces, _ = load_seqs(a.early)
F = {s["name"]: s for s in json.load(open(a.full + "/index.json"))["sequences"]}
people = sorted({s["subject"] for s in S})
start = [np.mean([np.asarray(E[s["frames"][:3]]).mean(0) for s in S if s["subject"] == u], 0) for u in people]
ref = np.mean(start, 0)
mean = np.mean([align(x.astype(np.float64), ref) for x in start], 0)
score = {x["seq"]: x["match"] for x in json.load(open(a.later)) if x["method"] == "this method" and x["K"] == a.K}
expr = lambda s: s["name"][len(s["subject"]) + 1:]
inside = nets[0][1].core_v.cpu().numpy()[:, None]


def shade(V):
    n = np.zeros_like(V); f = np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])
    for k in range(3):
        n += np.stack([np.bincount(faces[:, k], f[:, q], len(V)) for q in range(3)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n *= np.sign(n[:, 2].mean())
    return np.clip(n @ np.array([.38, .42, .82]), 0, 1)


rows = []
for e in a.show or sorted({expr(s) for s in S}):
    q = sorted((s for s in S if expr(s) == e and s["name"] in score), key=lambda s: score[s["name"]])
    s = q[len(q) // 2]
    net, fm, c = next(n for n in nets if s["subject"] in n[2]["test"])
    X = np.asarray(E[s["frames"]])[:a.K]
    M, base = (z.cpu().numpy() for z in clean_motion(net, fm, X))
    late = [i for i, t in zip(F[s["name"]]["frames"], F[s["name"]]["time"]) if t >= 24]
    others = [o["frames"][:3] for o in S if o["subject"] == s["subject"] and o is not s]
    L = reference((a.full, a.early, late, s["frames"], others, late[:1]))[0]
    print(f"{s['name']}: score {score[s['name']]:.2f}", flush=True)
    rows.append((e, X - base, X - X[0], M, L))
cols = [f"input: first {a.K} frames", f"frame difference x{a.alpha:.0f}", f"this method x{a.alpha:.0f}", "same person, later\n(real, not magnified)"]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def draw(q, d):
    V = mean + d * inside
    q.clear(); q.axis("off"); q.set_aspect("equal"); q.set_xlim(-1.0, 1.0); q.set_ylim(-1.05, 1.05)
    q.tripcolor(V[:, 0], V[:, 1], faces, shade(V), shading="gouraud", cmap="gray", vmin=.05, vmax=1.02)


if a.sheet:
    n = -(-len(rows) // 2)
    fig, ax = plt.subplots(7, n, figsize=(1.5 * n + .4, 10.1), squeeze=False, facecolor="white", dpi=a.dpi, height_ratios=[1, 1, 1, .12, 1, 1, 1])
    for q in ax.flat: q.axis("off")
    ax = np.delete(ax, 3, 0)
    for i, (e, X, D, M, L) in enumerate(rows):
        for k, d in enumerate((a.alpha * D[-1], a.alpha * M[-1], L)):
            draw(ax[i // n * 3 + k, i % n], d)
        ax[i // n * 3, i % n].set_title(e.replace("_", " "), fontsize=10)
    for k in range(6):
        ax[k, 0].text(-1.12, 0, (f"frame difference x{a.alpha:.0f}", f"this method x{a.alpha:.0f}", "later, real")[k % 3], rotation=90, va="center", ha="center",
                      fontsize=9, fontweight="bold" if k % 3 == 1 else "normal")
    fig.subplots_adjust(.045, .005, .995, .97, .02, .04)
    fig.savefig(out / "sheet.png"); print("saved", out / "sheet.png"); raise SystemExit
fig, ax = plt.subplots(len(rows), 4, figsize=(7.6, 1.86 * len(rows) + .42), squeeze=False, facecolor="white", dpi=a.dpi)
for t in range(a.K):
    for r, (e, X, D, M, L) in enumerate(rows):
        for k, d in enumerate((X[t], a.alpha * D[t], a.alpha * M[t], L)):
            draw(ax[r, k], d)
            if r == 0: ax[r, k].set_title(cols[k], fontsize=9.5, fontweight="bold" if k == 2 else "normal")
        ax[r, 0].text(-1.1, 0, e.replace("_", " "), rotation=90, va="center", ha="center", fontsize=9.5)
    fig.subplots_adjust(.045, .005, .995, 1 - .42 / fig.get_figheight(), .02, .02)
    fig.canvas.draw()
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).save(out / f"{t:02d}.png")
im = [Image.open(out / f"{t:02d}.png").quantize(64, dither=Image.Dither.NONE) for t in range(a.K)]
im[0].save(out / "coma.gif", save_all=True, append_images=im[1:] + [im[-1]] * 5, duration=150, loop=0, optimize=False)
print("saved", out)

"""python evaluate.py clean --net results/motion.pt

A) Known truth: held-out subjects' real jitter (shuffled frames) + facial-action motions that were NOT
   used in training (that uses random blobs), re-aligned like real data. All methods get the true apex.
B) Real motion, no truth: (1) can the method tell real frame order from shuffled order?
   (2) do two estimates from disjoint halves of the frames (independent jitter) agree?"""
import argparse, json, os
import numpy as np, torch
from multiprocessing import Pool
from clean import align, jitter_only
from core import load_seqs, load_net, clean_motion, split

ACTIONS = ["inner brow raise", "brow raise", "brow lower", "cheek raise", "nose wrinkle", "smile", "one-sided smile", "lip corner down", "jaw drop", "lip press"]


def action(m, name):
    """unit motion (largest displacement 1) on the mean face m; half face height = 1"""
    x, y = m[:, 0], m[:, 1]
    G = lambda cx, cy, sx, sy: np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    d = np.zeros_like(m)
    for s in (-1, 1):
        if name == "inner brow raise": d[:, 1] += G(s * .16, .52, .15, .16)
        elif name == "brow raise": w = G(s * .36, .54, .30, .18); d[:, 1] += w; d[:, 2] -= .2 * w
        elif name == "brow lower": w = G(s * .22, .50, .22, .15); d[:, 1] -= .8 * w; d[:, 0] -= .6 * s * w
        elif name == "cheek raise": w = G(s * .40, .0, .24, .22); d[:, 1] += .8 * w; d[:, 2] += .5 * w
        elif name == "nose wrinkle": d[:, 1] += G(s * .10, .02, .13, .20)
        elif name == "smile" or (name == "one-sided smile" and s == 1):
            w = G(s * .28, -.50, .20, .17); d[:, 0] += .7 * s * w; d[:, 1] += .6 * w; d[:, 2] -= .35 * w
        elif name == "lip corner down": w = G(s * .26, -.54, .17, .14); d[:, 1] -= w; d[:, 0] += .2 * s * w
    if name == "jaw drop":
        w = 1 / (1 + np.exp((y + .52) / .02)) * np.exp(-(x / .55) ** 4); d[:, 1] -= w; d[:, 2] -= .4 * w
    if name == "lip press": d[:, 1] -= np.tanh((y + .52) / .04) * G(0, -.52, .24, .10); d[:, 2] -= .4 * G(0, -.52, .24, .10)
    return d / np.linalg.norm(d, axis=1).max()


def profile(T, rng):
    t0, tp, te = rng.uniform(.05, .2) * T, rng.uniform(.4, .6) * T, rng.uniform(.8, 1.) * T
    t = np.arange(T)
    s = lambda z: np.sin(np.clip(z, 0, 1) * np.pi / 2) ** 2
    return s((t - t0) / (tp - t0)) * (1 - s((t - tp) / (te - tp)))


def make(job):
    root, frames, act, amp, seed, detrend = job
    rng = np.random.default_rng(seed)
    A = np.asarray(np.load(root + "/frames.npy", mmap_mode="r")[frames], np.float64)
    if detrend:
        A = A.mean(0) + jitter_only(A, detrend)
    A = A[rng.permutation(len(frames))]
    p = profile(len(A), rng)
    A = A + p[:, None, None] * act * amp
    ref = np.median(A, 0)
    A = np.stack([align(x, ref) for x in A])
    k = int(p.argmax())
    return A.astype(np.float32), k, ((p[k] - p[0]) * act * amp).astype(np.float32)


def tsmooth(A, s):
    if not s:
        return A
    t = torch.arange(len(A), device=A.device).float()
    w = torch.exp(-.5 * ((t[:, None] - t[None]) / s) ** 2)
    return torch.tensordot(w / w.sum(1, keepdim=True), A, 1)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("data"); pa.add_argument("--net", default="results/motion.pt"); pa.add_argument("--test", help="override the held-out subjects")
    pa.add_argument("--amps", type=float, nargs="+", default=[.02, .04, .08])
    pa.add_argument("--shuffles", type=int, default=39); pa.add_argument("--fig", default="results/evaluation.png")
    pa.add_argument("--detrend", type=float, default=0, help="as in train.py: use only the jitter of the sequences in test A")
    pa.add_argument("--json", help="write the per-sequence numbers of test A and B")
    pa.add_argument("--workers", type=int, default=min(10, os.cpu_count()))
    a = pa.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, fm, c = load_net(a.net, dev)
    A, S, mean, faces, mask = load_seqs(a.data)
    names = split(S, a.test) if a.test or not c.get("test") else c["test"]
    held = [s for s in S if s["subject"] in names]
    ins = fm.core_v > .5                          # expression area, same for all methods

    def blur(D, s):                                         # spatial Gaussian on the face map
        if not s:
            return D
        r = int(3 * s); g = torch.exp(-.5 * (torch.arange(-r, r + 1, device=dev).float() / s) ** 2)
        I = fm.img(D[None])[0][:, None]; V = fm.valid[None, None].float()
        f = lambda z: torch.nn.functional.conv2d(torch.nn.functional.conv2d(z, g[None, None, None], padding=(0, r)), g[None, None, :, None], padding=(r, 0))
        return fm.vtx((f(I * V) / f(V).clamp_min(1e-3))[:, 0][None])[0]

    def new(X):
        return clean_motion(net, fm, X)[0]

    def methods(X, k):
        X = torch.as_tensor(X, device=dev)
        out = {"two frames (raw)": X[k] - X[0]}
        for st in (1, 2, 3):
            Y = tsmooth(X, st)
            for ss in (0, 2, 5):
                out[f"filter t{st} s{ss}"] = blur(Y[k] - Y[0], ss)
        out["new"] = new(X)[k]
        return out

    # ---------------------------------------------------------------- A
    print(f"A) {len(held)} held-out sequences, known motion. err = |estimate - truth| / |truth| in the face region (0 perfect, 1 = output nothing)")
    demo, rec = [], []
    for amp in a.amps:
        jobs = [(a.data, s["frames"], action(mean, ACTIONS[i % len(ACTIONS)]), amp, i, a.detrend) for i, s in enumerate(held)]
        R, per = {}, {}
        with Pool(a.workers) as pool:
            for i, (X, k, M) in enumerate(pool.imap(make, jobs)):
                M = torch.tensor(M, device=dev)
                o = methods(X, k)
                for n, D in o.items():
                    d, m = D[ins], M[ins]
                    e = ((d - m).norm() / m.norm()).item()
                    R.setdefault(n, []).append((e, ((d * m).sum() / (m * m).sum()).item(), ((d * m).sum() / d.norm().clamp_min(1e-9) / m.norm()).item(), D[~ins].norm(dim=1).mean().item()))
                    rec.append(dict(amp=amp, seq=held[i]["name"], subject=held[i]["subject"], action=ACTIONS[i % len(ACTIONS)], method=n, err=e, gain=R[n][-1][1], corr=R[n][-1][2]))
                    if n == "new":
                        per.setdefault(ACTIONS[i % len(ACTIONS)], []).append(e)
                if amp == a.amps[len(a.amps) // 2] and i in (1, 2, 5, 8):
                    demo.append((f"{ACTIONS[i]}", M, {n: o[n] for n in o if not n.startswith("filter")}, X, k))
        best = min((n for n in R if n.startswith("filter")), key=lambda n: np.median([r[0] for r in R[n]]))
        print(f" largest motion {amp} (about {amp*80:.1f} mm)")
        for n in R:
            if n.startswith("filter") and n not in (best, "filter t2 s0"):
                continue
            e, g, co, ou = np.median(R[n], 0)
            print(f"  {n + (' <- best filter on this test' if n == best else ''):46s} err {e:5.2f}  gain {g:5.2f}  corr {co:5.2f}  outside {ou:.4f}")
        print("   new, err per action:", {k: round(float(np.median(v)), 2) for k, v in per.items()}, flush=True)

    # ---------------------------------------------------------------- B
    est = {"filter t2 s0": lambda X: tsmooth(X, 2) - tsmooth(X, 2)[:1], "new": new}
    rng = np.random.default_rng(0)
    print("B) real sequences")
    hit = {n: 0 for n in est}; rel = {n: [[], []] for n in est}; size = []
    for s in held:
        X = torch.tensor(np.asarray(A[s["frames"]]), device=dev)
        for n, f in est.items():
            stat = lambda Z: f(Z)[:, ins].norm(dim=-1).mean(1).max().item()
            t = stat(X)
            c_ = int(np.sum([stat(X[torch.as_tensor(rng.permutation(len(X)), device=dev)]) >= t for _ in range(a.shuffles)]))
            hit[n] += c_ < .05 * (a.shuffles + 1)
            rec.append(dict(test="order", seq=s["name"], subject=s["subject"], method=n, p=(c_ + 1) / (a.shuffles + 1), size=t))
            if n == "new":
                size.append((t, s["name"]))
            if len(X) >= 14:
                for z in range(4):
                    Y = X if z == 0 else X[torch.as_tensor(rng.permutation(len(X)), device=dev)]
                    L = len(Y) // 2 * 2
                    U, V = f(Y[0:L:2])[:, ins], f(Y[1:L:2])[:, ins]
                    k = (U.norm(dim=-1).mean(1) + V.norm(dim=-1).mean(1)).argmax()
                    r = ((U[k] * V[k]).sum() / (U[k].norm() * V[k].norm()).clamp_min(1e-9)).item()
                    rel[n][z > 0].append(r)
    for n in est:
        print(f"  {n:14s} detects real order (p<=0.05) in {hit[n]}/{len(held)} sequences (chance {len(held)*.05:.0f});  "
              f"half-split agreement: real {np.mean(rel[n][0]):.2f}, shuffled {np.mean(rel[n][1]):.2f}")
    if a.json:
        json.dump(rec, open(a.json, "w"))
    size.sort(reverse=True)
    print("  largest recovered motions:", [(n, round(t, 4)) for t, n in size[:6]])

    # ---------------------------------------------------------------- figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if demo:
        cols = ["truth"] + list(demo[0][2])
        fig, ax = plt.subplots(len(demo), len(cols), figsize=(2.6 * len(cols), 2.9 * len(demo)), squeeze=False)
        for r, (n, M, o, X, k) in enumerate(demo):
            for q, cn in enumerate(cols):
                D = (M if cn == "truth" else o[cn]).cpu().numpy()
                h = ax[r, q].scatter(mean[:, 0], mean[:, 1], c=np.linalg.norm(D, axis=1), s=.6, cmap="viridis", vmin=0, vmax=a.amps[len(a.amps) // 2], rasterized=True)
                j = np.random.default_rng(0).permutation(len(mean))[:350]
                ax[r, q].quiver(mean[j, 0], mean[j, 1], D[j, 0], D[j, 1], color="w", scale=.6, width=.004)
                ax[r, q].set_aspect("equal"); ax[r, q].axis("off")
                if r == 0: ax[r, q].set_title(cn, fontsize=11)
            ax[r, 0].text(-1.3, 0, n, rotation=90, va="center", fontsize=10)
        fig.colorbar(h, ax=ax, orientation="horizontal", fraction=.02, pad=.01, label="estimated motion (half face height = 1)")
        fig.savefig(a.fig, dpi=80, bbox_inches="tight")

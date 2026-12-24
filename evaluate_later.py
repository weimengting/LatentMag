"""python evaluate_later.py FULL EARLY --nets a.pt [b.pt ...] [--json out.json]

Truth from the future: is the motion recovered from the first, still weak frames of a sequence the expression
that the same person makes later on? FULL = pack of whole sequences (index.json with "time"), EARLY =
clean.py output of their first frames.

The reference never touches the early frames of the sequence, because shared jitter would inflate every
score: it is (mean of the strongest later frames) - (neutral face from the OTHER sequences of the person).
  match : cosine with that reference in the expression area
  own   : 12-way choice among the later expressions of the same person
  other : 12-way choice among the average expressions of all OTHER people (recognition without a classifier)
  (limit) : average of frames 17-21 minus an independent neutral face, i.e. frame 18 almost without jitter
Every sequence is scored by the network that had its subject held out; a network without held-out subjects
in this data (trained on another dataset) scores all of them."""
import argparse, json, os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from multiprocessing import Pool
import numpy as np, torch
from clean import align
from core import load_seqs, load_net, clean_motion
from evaluate import tsmooth

p = argparse.ArgumentParser()
p.add_argument("full"); p.add_argument("early"); p.add_argument("--nets", nargs="+", required=True)
p.add_argument("--K", type=int, nargs="+", default=[6, 9, 12, 18]); p.add_argument("--start", type=int, default=24, help="first frame time used for the reference")
p.add_argument("--partial", action="store_true", help="score only the people held out by the given networks")
p.add_argument("--json"); p.add_argument("--fig"); p.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
a = p.parse_args() if __name__ == "__main__" else None


def reference(job):
    full, early, frames, early_frames, others, soon = job
    X, E = np.load(full + "/frames.npy", mmap_mode="r"), np.load(early + "/frames.npy", mmap_mode="r")
    ref = np.median(np.asarray(E[early_frames], np.float64), 0)
    N = [align(np.asarray(E[o], np.float64).mean(0), ref) for o in others]
    neutral, neutral2 = np.mean(N[::2], 0), np.mean(N[1::2], 0)          # independent halves
    Z = np.stack([align(np.asarray(X[f], np.float64), ref) for f in frames])
    d = np.linalg.norm(Z - neutral, axis=-1).mean(1)
    limit = np.mean([align(np.asarray(X[f], np.float64), ref) for f in soon], 0) - neutral2
    return (Z[d >= .85 * d.max()].mean(0) - neutral).astype(np.float32), float(d.max()), limit.astype(np.float32)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E, S, mean, faces, mask = load_seqs(a.early)
    F = {s["name"]: s for s in json.load(open(a.full + "/index.json"))["sequences"]}
    for s in S:
        s["expr"] = s["name"][len(s["subject"]) + 1:]
    jobs = []
    for s in S:
        f = F[s["name"]]
        late = [i for i, t in zip(f["frames"], f["time"]) if t >= a.start]
        soon = [i for i, t in zip(f["frames"], f["time"]) if 17 <= t <= 21]
        jobs.append((a.full, a.early, late, s["frames"], [o["frames"][:3] for o in S if o["subject"] == s["subject"] and o is not s], soon))
    with Pool(a.workers) as pool:
        R = pool.map(reference, jobs, chunksize=2)
    nets = [load_net(n, dev) for n in a.nets]
    ins = nets[0][1].core_v > .5; fm0 = nets[0][1]
    ref = torch.stack([torch.tensor(r[0], device=dev)[ins].flatten() for r in R]); ref = ref / ref.norm(dim=1, keepdim=True)
    subj, expr = np.array([s["subject"] for s in S]), np.array([s["expr"] for s in S])
    exprs = [str(e) for e in sorted(set(expr))]
    print(f"{len(S)} sequences, {len(set(subj))} people, expressions: {exprs}")
    print(f"later expression, mean displacement at its strongest: median {np.median([r[1] for r in R]):.3f}")
    proto = {u: torch.stack([ref[np.flatnonzero((subj != u) & (expr == e))].mean(0) for e in exprs]) for u in set(subj)}
    proto = {u: v / v.norm(dim=1, keepdim=True) for u, v in proto.items()}

    def blur(D, s):
        if not s: return D
        r = int(3 * s); g = torch.exp(-.5 * (torch.arange(-r, r + 1, device=dev).float() / s) ** 2)
        I = fm0.img(D[None])[0][:, None]; V = fm0.valid[None, None].float()
        f = lambda z: torch.nn.functional.conv2d(torch.nn.functional.conv2d(z, g[None, None, None], padding=(0, r)), g[None, None, :, None], padding=(r, 0))
        return fm0.vtx((f(I * V) / f(V).clamp_min(1e-3))[:, 0][None])[0]

    rec, seen = [], []
    show = {}
    for i, s in enumerate(S):
        X0 = torch.tensor(np.asarray(E[s["frames"]]), device=dev)
        net, fm, c = next((n for n in nets if s["subject"] in (n[2].get("test") or [])), nets[0])
        if s["subject"] not in set(subj) & set(c.get("test") or []) and set(c.get("test") or []) & set(subj):
            if a.partial: continue
            raise SystemExit(f"{s['subject']} was not held out by any network")
        own = np.flatnonzero(subj == s["subject"])
        for K in a.K:
            if len(X0) < K: continue
            X = X0[:K]; k = K - 1
            out = {"two frames": X[k] - X[0]}
            for st in (1, 2, 3):
                Y = tsmooth(X, st)
                for ss in (0, 2, 5):
                    out[f"filter t{st} s{ss}"] = blur(Y[k] - Y[0], ss)
            if K == 18: out["(limit)"] = torch.tensor(R[i][2], device=dev)
            out["this method"] = clean_motion(net, fm, X)[0][k]
            for n, D in out.items():
                d = D[ins].flatten(); size = float(D[ins].norm(dim=1).mean()); d = d / d.norm().clamp_min(1e-9)
                q = ref[own] @ d; z = proto[s["subject"]] @ d
                rec.append(dict(K=K, seq=s["name"], subject=s["subject"], expr=s["expr"], method=n, match=float(ref[i] @ d), size=size,
                                own=bool(expr[own[int(q.argmax())]] == s["expr"]), other=bool(exprs[int(z.argmax())] == s["expr"])))
            if K == a.K[-1]:
                show[s["name"]] = (out["two frames"].cpu().numpy(), out["this method"].cpu().numpy(), R[i][0])
    if a.json: json.dump(rec, open(a.json, "w"))
    scored = sorted({x["subject"] for x in rec})
    for K in a.K:
        r = [x for x in rec if x["K"] == K]; ms = list(dict.fromkeys(x["method"] for x in r))
        avg = lambda m, key: np.mean([np.mean([x[key] for x in r if x["method"] == m and x["subject"] == u]) for u in scored])
        best = max((m for m in ms if m.startswith("filter")), key=lambda m: avg(m, "match"))
        bc = max((m for m in ms if m.startswith("filter")), key=lambda m: avg(m, "other"))
        print(f"first {K} frames (mean over people; chance for the 12-way choices {1/len(exprs):.2f})")
        for m in dict.fromkeys(["two frames", "filter t2 s0", best, bc, "this method"] + ["(limit)"] * (K == 18)):
            tag = " <- best filter, match" if m == best else " <- best filter, other" if m == bc else ""
            print(f"  {m + tag:36s} match {avg(m,'match'):.3f}   own {avg(m,'own'):.2f}   other people {avg(m,'other'):.2f}   size {avg(m,'size'):.4f}")
        per = {u: (np.mean([x["match"] for x in r if x["method"] == "this method" and x["subject"] == u]), np.mean([x["match"] for x in r if x["method"] == best and x["subject"] == u])) for u in scored}
        print(f"  better match than the best filter for {sum(x > y for x, y in per.values())}/{len(per)} people", flush=True)
    if a.fig:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        last = {x["seq"]: x["match"] for x in rec if x["K"] == a.K[-1] and x["method"] == "this method"}
        # one sequence per expression: the one with the MEDIAN match, not the best
        pick = []
        for e in exprs:
            q = sorted([n for n in last if n.endswith("_" + e)], key=last.get); pick += q[len(q) // 2:][:1]
        fig, ax = plt.subplots(3, len(pick), figsize=(1.9 * len(pick), 6.8), squeeze=False)
        for c_, n in enumerate(pick):
            for r_, D in enumerate(show[n]):
                w = np.linalg.norm(D, axis=1) * fm0.core_v.cpu().numpy()
                ax[r_, c_].tripcolor(mean[:, 0], mean[:, 1], faces, w, shading="gouraud", cmap="viridis", vmin=0, vmax=np.quantile(w, .995), rasterized=True)
                ax[r_, c_].set_aspect("equal"); ax[r_, c_].axis("off")
            ax[0, c_].set_title(n.split("_", 1)[1].replace("_", " "), fontsize=9)
        for r_, t in enumerate(("two early frames", "this method,\nearly frames", "same person,\nlater expression")):
            ax[r_, 0].text(-1.25, 0, t, rotation=90, va="center", ha="center", fontsize=9)
        fig.tight_layout(); fig.savefig(a.fig, dpi=80)

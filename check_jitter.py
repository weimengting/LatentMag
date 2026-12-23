"""python check_jitter.py clean     Is there expression motion above the registration jitter?

Null test: shuffling the frames of a sequence destroys real motion over time but keeps the jitter.
Reported is the (smoothed) largest displacement from the first frame, true order / shuffled order.
1.0 means that nothing beyond jitter can be seen."""
import json, sys
import numpy as np

d = sys.argv[1]
X = np.load(d + "/frames.npy", mmap_mode="r")
S = json.load(open(d + "/index.json"))["sequences"]
mask = np.load(d + "/mask.npy")
mean = X[[s["frames"][0] for s in S]].mean(0)
x, y = mean[:, 0], mean[:, 1]
sub = np.random.default_rng(0).permutation(len(mean))[:6000]
x, y, mk = x[sub], y[sub], mask[sub]
reg = {"all face": mk, "brows/eyes": mk & (y > .1), "nose/cheeks": mk & (y <= .1) & (y > -.35), "mouth/chin": mk & (y <= -.35), "outside": ~mk}
rng = np.random.default_rng(1)


def smooth(A, s):
    t = np.arange(len(A))
    w = np.exp(-.5 * ((t[:, None] - t[None]) / s) ** 2)
    return np.tensordot(w / w.sum(1, keepdims=True), A, 1)


def disp(A, r):
    return np.linalg.norm(A[:, r] - A[:1, r], axis=-1).mean(1).max()


data = [np.asarray(X[s["frames"]])[:, sub].astype(np.float64) for s in S]
for s in (1., 2., 3.):
    print(f"sigma {s}")
    T = {k: [] for k in reg}; N = {k: [] for k in reg}; hit = {k: 0 for k in reg}
    for A in data:
        a = smooth(A, s)
        sh = [smooth(A[rng.permutation(len(A))], s) for _ in range(19)]
        for k, r in reg.items():
            t, n = disp(a, r), [disp(b, r) for b in sh]
            T[k].append(t); N[k].append(np.mean(n)); hit[k] += t > max(n)
    for k in reg:
        q = np.array(T[k]) / np.array(N[k])
        print(f"  {k:12s} true {np.median(T[k]):.4f}  shuffled {np.median(N[k]):.4f}  ratio median {np.median(q):.2f} (90%: {np.quantile(q,.9):.2f})"
              f"  sequences with p<=0.05: {hit[k]}/{len(data)} (chance {len(data)*.05:.0f})", flush=True)

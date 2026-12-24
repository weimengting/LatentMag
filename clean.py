"""python clean.py packed clean

Registered scans often differ in scale and pose from frame to frame, and some registrations fail. For
every sequence: similarity-align all frames to a robust median face (trimmed, so that moving regions
do not drive the pose), drop outlier frames, optionally smooth over time, then bring all sequences to
one common pose and scale. The input folder is not changed."""
import argparse, json, os, shutil
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np

norm = lambda d: np.linalg.norm(d, axis=-1)


def fit(X, Y):
    """Similarity (s, R, t) with s X R + t ~ Y"""
    mx, my = X.mean(0), Y.mean(0)
    U, S, Vt = np.linalg.svd((X - mx).T @ (Y - my))
    D = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U * D) @ Vt
    s = (S * D).sum() / ((X - mx) ** 2).sum()
    return s, R, my - s * mx @ R


def align(X, Y, trim=.6, it=4):
    keep = slice(None)
    for _ in range(it):
        s, R, t = fit(X[keep], Y[keep])
        Z = s * X @ R + t
        r = norm(Z - Y)
        keep = r <= np.quantile(r, trim)
    return Z


def jitter_only(A, sigma):
    """Remove everything that changes smoothly over time (local linear fit, Gaussian weights) and rescale so
    that frame-to-frame independent jitter keeps its size. Needed when sequences contain strong real motion."""
    T = len(A); t = np.arange(T, dtype=float); H = np.zeros((T, T))
    for i in range(T):
        w = np.exp(-.5 * ((t - i) / sigma) ** 2); B = np.stack([np.ones(T), t - i], 1)
        H[i] = np.linalg.solve(B.T @ (w[:, None] * B), B.T * w)[0]
    Q = np.eye(T) - H
    return np.tensordot(Q / np.sqrt((Q ** 2).sum(1, keepdims=True)), A, 1)


def lag_curve(A, t, lags=(1, 2, 3, 5, 8)):
    out = []
    for k in lags:
        d = [((A[j] - A[i]) ** 2).sum(-1).mean() for i in range(len(t)) for j in range(i + 1, len(t)) if t[j] - t[i] == k]
        out.append(np.mean(d) if d else np.nan)
    return out


def one(job):
    path, frames, a = job
    A = np.asarray(np.load(path, mmap_mode="r")[frames], np.float64)
    if len(A) < a.min_frames:
        return None
    sub = np.random.default_rng(0).permutation(A.shape[1])[:1500]
    B = A[:, sub]
    r = np.array([[norm(align(x, y, it=2) - y).mean() if x is not y else 0 for x in B] for y in B])
    ref = A[np.median(r, 1).argmin()]
    ok = np.ones(len(A), bool)
    for _ in range(5):
        Z = np.stack([align(x, ref) for x in A])
        res = norm(Z - ref).mean(1)
        ok = res <= max(a.k * np.median(res), a.floor)
        if a.keep_motion:                                    # far from the median but close to a neighbour = motion
            step = norm(np.diff(Z, axis=0)).mean(1)
            near = np.minimum(np.r_[np.inf, step], np.r_[step, np.inf])
            ok |= near <= max(a.k * np.median(near), a.floor)
        ref = np.median(Z[ok], 0)
    t = np.flatnonzero(ok)
    Z = Z[ok]
    lag = lag_curve(Z[:, sub], t)
    if a.smooth:
        w = np.exp(-.5 * ((t[:, None] - t[None]) / a.smooth) ** 2)
        Z = np.tensordot(w / w.sum(1, keepdims=True), Z, 1)
    return Z.astype(np.float32), ref, int((~ok).sum()), float(np.median(res[ok])), lag


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src"); p.add_argument("dst")
    p.add_argument("--k", type=float, default=2.0, help="drop frames whose residual exceeds k x the sequence median")
    p.add_argument("--floor", type=float, default=.02, help="...but never below this residual (half face height = 1)")
    p.add_argument("--max_res", type=float, default=.05, help="drop sequences whose median residual is above this")
    p.add_argument("--min_frames", type=int, default=8)
    p.add_argument("--keep_motion", action="store_true", help="for strong expressions: a frame is bad only if it also differs from both neighbours")
    p.add_argument("--smooth", type=float, default=0, help="Gaussian sigma over time, in frames")
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    a = p.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(exist_ok=True)
    info, mask = json.load(open(src / "index.json")), np.load(src / "mask.npy")
    S = info["sequences"]
    with Pool(a.workers) as pool:
        R = pool.map(one, [(src / "frames.npy", s["frames"], a) for s in S], chunksize=2)
    short = sum(r is None for r in R)
    keep = [i for i, r in enumerate(R) if r is not None and r[3] <= a.max_res and len(r[0]) >= a.min_frames]
    gone = [S[i]["name"] for i, r in enumerate(R) if r is not None and i not in set(keep)]
    print(f"{len(S)} sequences: {short} too short, {len(gone)} rejected {gone[:12]}, {len(keep)} kept; "
          f"{sum(R[i][2] for i in keep)} bad frames dropped, {sum(len(R[i][0]) for i in keep)} frames left, "
          f"{len({S[i]['subject'] for i in keep})} subjects")
    lag = np.array([R[i][4] for i in keep])
    print("rms change after 1,2,3,5,8 frames:", np.round(np.sqrt(np.nanmedian(lag, 0)), 4),
          " (flat curve = registration jitter, rising = real motion)")
    # common pose for all sequences
    G = np.stack([R[i][1] for i in keep])
    G -= G.mean(1, keepdims=True); G /= np.sqrt((G ** 2).sum((1, 2), keepdims=True) / G.shape[1])
    m = G[0]
    for _ in range(5):
        m = np.mean([align(g, m, trim=1.) for g in G], 0)
        m -= m.mean(0); m /= np.sqrt((m ** 2).sum() / len(m))
    old = np.load(src / "frames.npy", mmap_mode="r")[[S[i]["frames"][0] for i in keep]].mean(0)
    s, Q, t = fit(m, old)
    m = s * m @ Q + t                                       # back to the upright pose of the input
    m = (m - (m.min(0) + m.max(0)) / 2) / (np.ptp(m[:, 1]) / 2)
    X, index, motion, outer = [], [], [], []
    for i in keep:
        Z, ref = R[i][0], R[i][1]
        s, Q, t = fit(ref, m)
        Z = (s * Z @ Q + t).astype(np.float32)
        d = norm(Z - Z[0])
        k = d[:, mask].mean(1).argmax()
        motion.append(d[k, mask].mean()); outer.append(d[k, ~mask].mean())
        index.append(dict(subject=S[i]["subject"], name=S[i]["name"], frames=list(range(len(X), len(X) + len(Z)))))
        X.extend(Z)
    X = np.stack(X)
    print(f"onset->apex motion: face {np.median(motion):.4f} (10-90%: {np.quantile(motion,.1):.4f}-{np.quantile(motion,.9):.4f}), "
          f"outside {np.median(outer):.4f}; identity spread {norm(X[[q['frames'][0] for q in index]] - m).mean():.4f}")
    np.save(dst / "frames.npy", X)
    json.dump(dict(center=[0, 0, 0], scale=info["scale"], sequences=index), open(dst / "index.json", "w"))
    for f in ("faces.npy", "mask.npy"):
        shutil.copy(src / f, dst / f)

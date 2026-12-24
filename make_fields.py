"""python make_fields.py FULL EARLY out.npz     real expression displacements from the later frames of every sequence

Displacement = average of three neighbouring frames - neutral face from the person's other sequences.
train.py uses only the fields of people that are not held out."""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
from clean import align


def one(job):
    full, early, late, mine, others = job
    X, E = np.load(full + "/frames.npy", mmap_mode="r"), np.load(early + "/frames.npy", mmap_mode="r")
    ref = np.median(np.asarray(E[mine], np.float64), 0)
    neutral = np.mean([align(np.asarray(E[o], np.float64).mean(0), ref) for o in others], 0)
    Z = np.stack([align(np.asarray(X[f], np.float64), ref) for f in late])
    Z = np.stack([Z[max(0, i - 1):i + 2].mean(0) for i in range(len(Z))]) - neutral
    d = np.linalg.norm(Z, axis=-1).mean(1); ok = np.flatnonzero(d > .35 * d.max())
    return Z[ok[np.linspace(0, len(ok) - 1, min(8, len(ok))).round().astype(int)]].astype(np.float16)


if __name__ == "__main__":
    full, early, out = sys.argv[1:4]
    S = json.load(open(early + "/index.json"))["sequences"]
    F = {s["name"]: s for s in json.load(open(full + "/index.json"))["sequences"]}
    jobs = [(full, early, F[s["name"]]["frames"], s["frames"], [o["frames"][:3] for o in S if o["subject"] == s["subject"] and o is not s]) for s in S]
    with Pool(min(12, os.cpu_count())) as p:
        R = p.map(one, jobs, chunksize=2)
    np.savez(out, field=np.concatenate(R), subject=np.repeat([s["subject"] for s in S], [len(r) for r in R]),
             expr=np.repeat([s["name"][len(s["subject"]) + 1:] for s in S], [len(r) for r in R]))
    print(sum(map(len, R)), "fields,", os.path.getsize(out) // 1000000, "MB")

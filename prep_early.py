"""python prep_early.py packed_full packed_early --frames 18     keep only the first frames of every sequence"""
import argparse, json, os
from pathlib import Path
import numpy as np
from core import auto_mask
p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("dst"); p.add_argument("--frames", type=int, default=18); a = p.parse_args()
s, d = Path(a.src).resolve(), Path(a.dst); d.mkdir(exist_ok=True)
q = json.load(open(s / "index.json"))
for x in q["sequences"]:
    x["frames"] = [f for f, t in zip(x["frames"], x["time"]) if t < a.frames]
q["sequences"] = [x for x in q["sequences"] if len(x["frames"]) >= 12]
json.dump(q, open(d / "index.json", "w"))
for f in ("frames.npy", "faces.npy"):
    if (d / f).is_symlink() or (d / f).exists(): os.remove(d / f)
    os.symlink(s / f, d / f)
X = np.load(s / "frames.npy", mmap_mode="r")
np.save(d / "mask.npy", auto_mask(np.mean([X[x["frames"][0]] for x in q["sequences"]], 0)))
print(len(q["sequences"]), "sequences,", sum(len(x["frames"]) for x in q["sequences"]), "frames")

"""python magnify.py clean --net results/motion.pt --seq S01_002 --alpha 4 --out results/mag
Writes every frame of the magnified sequence as OBJ (clean neutral face + alpha * clean motion)."""
import argparse
from pathlib import Path
import numpy as np, torch
from core import load_seqs, load_net, clean_motion, write_obj

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("--net", default="results/motion.pt"); p.add_argument("--seq", required=True)
p.add_argument("--alpha", type=float, default=4.); p.add_argument("--out", default="results/mag")
a = p.parse_args()
net, fm, _ = load_net(a.net, "cuda" if torch.cuda.is_available() else "cpu")
A, S, *_ = load_seqs(a.data)
s = next(q for q in S if q["name"] == a.seq)
M, base = clean_motion(net, fm, A[s["frames"]])
o = Path(a.out) / a.seq
o.mkdir(parents=True, exist_ok=True)
faces = np.load(Path(a.data) / "faces.npy")
write_obj(o / "neutral.obj", base.cpu().numpy(), faces)
for t, m in enumerate(M):
    write_obj(o / f"{t:03d}.obj", (base + a.alpha * m).cpu().numpy(), faces)
print("largest motion before magnification", float(M.norm(dim=-1).max()), "->", o)

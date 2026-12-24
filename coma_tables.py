"""python coma_tables.py [RESULTS]     tables of run_coma.sh, paired over people (Wilcoxon signed-rank)"""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon
D = sys.argv[1] if len(sys.argv) > 1 else "results"
load = lambda n: json.load(open(f"{D}/{n}.json"))
best = lambda R, score: max({x["method"] for x in R if x["method"].startswith("filter")}, key=score)
folds = [i for i in range(1, 99) if os.path.exists(f"{D}/a_new_{i}.json")]

print("1) known motion added to the jitter of CoMA, median |estimate - truth| / |truth|")
for people, tag in (("new", "people not in training"), ("seen", "people in training")):
    P = [x for i in folds for x in load(f"a_{people}_{i}") if "amp" in x]
    for amp in sorted({x["amp"] for x in P}):
        r = [x for x in P if x["amp"] == amp]; med = lambda n: np.median([x["err"] for x in r if x["method"] == n])
        b = best(r, lambda n: -med(n))
        print(f"  {tag:23s} {amp*80:.1f} mm   two frames {med('two frames (raw)'):.2f}   {b} {med(b):.2f}   this method {med('new'):.2f}")

R = load("later_coma"); U = sorted({x["subject"] for x in R})
for key, tag in (("match", "similarity to the later expression of the same person"), ("own", "choice among the person's own later expressions"),
                 ("other", "choice among the average expressions of other people")):
    print(f"2) {tag}, mean over {len(U)} people")
    for K in sorted({x["K"] for x in R}):
        r = [x for x in R if x["K"] == K]
        per = lambda n: np.array([np.mean([x[key] for x in r if x["method"] == n and x["subject"] == u]) for u in U])
        b = best(r, lambda n: per(n).mean()); d = per("this method") - per(b)
        print(f"  first {K:2d} frames   two frames {per('two frames').mean():.3f}   {b} {per(b).mean():.3f}   this method {per('this method').mean():.3f}"
              f"   better {(d > 0).sum()} worse {(d < 0).sum()}  p={wilcoxon(d).pvalue if d.any() else 1:.3f}")

if os.path.exists(f"{D}/later_hidden.json"):
    H = load("later_hidden"); hidden = load("hidden")
    print("3) only sequences whose expression was hidden from training: similarity to the later expression")
    for K in sorted({x["K"] for x in R}):
        r, h = ([x for x in Q if x["K"] == K and x["expr"] in hidden[x["subject"]]] for Q in (R, H))
        m = lambda Q, n: np.mean([x["match"] for x in Q if x["method"] == n]); b = best(r, lambda n: m(r, n))
        f = {x["seq"]: x["match"] for x in r if x["method"] == b}
        w = sum(x["match"] > f[x["seq"]] for x in h if x["method"] == "this method")
        print(f"  first {K:2d} frames   {b} {m(r, b):.3f}   in training {m(r, 'this method'):.3f}   hidden {m(h, 'this method'):.3f}   (hidden better than the filter in {w} of {len(f)})")

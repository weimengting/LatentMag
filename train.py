"""python train.py clean --out results/motion.pt        (input: the unsmoothed output of clean.py)"""
import argparse, copy, os, time
import numpy as np, torch
from clean import jitter_only
from core import FaceMap, MotionNet, random_motion, expression_motion, load_seqs, split, UNIT

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("--out", default="results/motion.pt")
p.add_argument("--test", help="held-out subjects, e.g. S08,S09; none = train on everybody; default: every fifth")
p.add_argument("--steps", type=int, default=12000); p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=4e-4); p.add_argument("--R", type=int, default=96)
p.add_argument("--ch", type=int, nargs="+", default=[32, 64, 128, 192])
p.add_argument("--detrend", type=float, default=0, help="remove smooth motion from the jitter examples (sigma in frames, e.g. 1.5); for strong expressions")
p.add_argument("--motions", help="expression displacements from make_fields.py; only those of non-held-out people are used")
p.add_argument("--skip_expr", default="", help="comma separated expressions to leave out of --motions")
p.add_argument("--p_real", type=float, default=.7, help="share of batches that use --motions")
p.add_argument("--init", help="continue from this checkpoint")
a = p.parse_args()
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
A, S, mean, faces, mask = load_seqs(a.data)
fm = FaceMap(mean, faces, mask, a.R, dev)
held = split(S, a.test)
print("held out:", held)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
bank = []
for s in S:
    if s["subject"] in held:
        continue
    r = np.asarray(A[s["frames"]], np.float64)
    r = jitter_only(r, a.detrend) if a.detrend else (r - r.mean(0)) * (len(r) / (len(r) - 1)) ** .5
    bank.append(fm.img(r).half())
print(f"{len(bank)} jitter sequences, rms per frame {np.sqrt(np.mean([(b.float()[:, :, fm.valid] ** 2).sum(1).mean().item() for b in bank])):.4f}, "
      f"round trip error of the mean face {(fm.vtx(fm.xyz[None])[0].cpu().numpy() - mean).__abs__().mean():.5f}", flush=True)

fields = None
if a.motions:
    z = np.load(a.motions)
    ok = ~np.isin(z["subject"], held) & ~np.isin(z["expr"], a.skip_expr.split(","))
    fields = torch.cat([fm.img(z["field"][q].astype(np.float32)) for q in np.array_split(np.flatnonzero(ok), 1 + ok.sum() // 32)]).half()
    print(f"{len(fields)} real displacement fields of {len(set(z['subject'][ok]))} training people, {len(set(z['expr'][ok]))} expressions", flush=True)
ramp = .4 if a.motions else 0.


def jitter(B, T):
    """Real frames in random order. Two sequences are sometimes blended for variety."""
    out = []
    ok = [i for i, b in enumerate(bank) if len(b) >= T]
    for _ in range(B):
        f = lambda: (lambda b: b[torch.randperm(len(b), device=dev)[:T]].float())(bank[ok[rng.integers(len(ok))]])
        n = f()
        if rng.random() < .5:
            w = rng.uniform(0, np.pi / 2); n = np.cos(w) * n + np.sin(w) * f()
        if rng.random() < .5:
            n = n.flip(-1) * torch.tensor([-1., 1, 1], device=dev).view(3, 1, 1)
        out.append(n * float(np.exp(rng.uniform(np.log(.6), np.log(1.6)))))
    return torch.stack(out)


net = MotionNet(tuple(a.ch)).to(dev)
if a.init:
    net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["state"])
ema = copy.deepcopy(net).eval()
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.05)
print(f"{sum(q.numel() for q in net.parameters())/1e6:.1f}M parameters, {dev}", flush=True)
w = fm.valid.float(); w = w / w.sum()
Lmax = max(len(b) for b in bank)
t0, log = time.time(), []
for it in range(a.steps):
    T = int(rng.integers(8, min(Lmax, 25)))
    M = expression_motion(fm, fields, a.batch, T) if fields is not None and rng.random() < a.p_real else random_motion(fm, a.batch, T, p_ramp=ramp)
    M = M * fm.valid
    rim = random_motion(fm, a.batch, T, (fm.core < .5) & fm.valid, p_zero=.4) * (fm.valid.float() - fm.core)
    x = M + jitter(a.batch, T) + rim                  # slow drift at the rim is a nuisance, not a target
    y = (M - M[:, :1]) * fm.core
    with torch.autocast(dev, torch.bfloat16):
        z = net(x, fm)
    e = ((z - y) ** 2).sum(2).mul(w).sum((-1, -2)).mean(1)          # per sample, face average
    s = (y ** 2).sum(2).mul(w).sum((-1, -2)).mean(1)
    loss = (e / (s + (.1 * UNIT) ** 2)).clamp(max=20).mean()
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
    opt.step(); sched.step()
    with torch.no_grad():
        k = min(.999, (it + 1) / (it + 10))
        for q, r in zip(ema.parameters(), net.parameters()):
            q.lerp_(r, 1 - k)
    log.append((e.sum().item(), s.sum().item(), loss.item()))
    if it % max(1, a.steps // 40) == 0 or it == a.steps - 1:
        E, Q, l = np.array(log).sum(0); log = []
        print(f"{it:6d} {time.time()-t0:5.0f}s  unexplained motion energy {E/Q:.3f}", flush=True)
        torch.save(dict(state=ema.state_dict(), ch=a.ch, R=a.R, mean=mean, faces=faces, mask=mask, test=held), a.out)
if dev == "cuda":
    print(f"peak GPU memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
print("saved", a.out)

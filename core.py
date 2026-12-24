"""Micro-motion magnification for registered 3D face sequences.

Idea: registration jitter is (measurably) independent from frame to frame, expression motion is not.
A network sees the WHOLE sequence as displacement images on a common face map and is trained to
recover known smooth motions that were added to REAL jitter (frames of real sequences in random
order, which destroys their own motion). Magnification is then  clean neutral + alpha * clean motion."""
import json
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch import nn

UNIT = 0.01          # network unit: 1% of half the face height, about the size of the jitter


class FaceMap:
    """Vertices <-> R x R image (cylindrical unwrapping of the mean face)."""

    def __init__(self, mean, faces, mask, R=96, dev="cpu"):
        self.R, self.dev, self.n = R, dev, len(mean)
        zc = mean[:, 2].min() - .3
        u = np.arctan2(mean[:, 0], mean[:, 2] - zc)
        a = np.abs(u).max()
        self.uv = uv = np.stack([(u / a * .47 + .5) * (R - 1), (.5 - .47 * mean[:, 1] / np.abs(mean[:, 1]).max()) * (R - 1)], 1)
        px = np.stack(np.meshgrid(np.arange(R), np.arange(R)), -1).reshape(-1, 2)
        d, j = cKDTree(uv).query(px, k=12)
        ok = d[:, 0] < 1.0
        w = np.exp(-.5 * (d / .7) ** 2) * ok[:, None]
        w /= w.sum(1, keepdims=True) + 1e-12
        self.to_img = self._sp(np.repeat(np.arange(R * R), 12), j.ravel(), w.ravel(), (R * R, self.n))
        self.valid = torch.tensor(ok.reshape(R, R), device=dev)
        q = np.flatnonzero(ok)                              # smooth kernel: no grid pattern after magnification
        d, j = cKDTree(px[q]).query(uv, k=16)
        w = np.exp(-.5 * ((d - d[:, :1]) * (d + d[:, :1])) / .9 ** 2); w /= w.sum(1, keepdims=True)
        self.to_vtx = self._sp(np.repeat(np.arange(self.n), 16), q[j].ravel(), w.ravel(), (self.n, R * R))
        nv = np.zeros_like(mean); fn = np.cross(mean[faces[:, 1]] - mean[faces[:, 0]], mean[faces[:, 2]] - mean[faces[:, 0]])
        for k in range(3):
            np.add.at(nv, faces[:, k], fn)
        nv /= np.linalg.norm(nv, axis=1, keepdims=True) + 1e-12
        if (nv[:, 2]).mean() < 0:
            nv = -nv
        self.xyz, self.nrm = self.img(mean[None])[0], F.normalize(self.img(nv[None])[0], dim=0)
        # Expression area with a soft border. Scans are unreliable at the rim (hair, jaw line, occlusion):
        # registration drifts there slowly over time, which looks like motion but is not an expression.
        r = (np.abs(mean[:, 0] / .71) ** 3 + np.abs((mean[:, 1] + .12) / .97) ** 3) ** (1 / 3)
        q = np.clip((1.02 - r) / .17, 0, 1); q = (q * q * (3 - 2 * q)).astype(np.float32)
        y = mean[:, 1]                                      # and keep away from the side border at every height
        yy = np.linspace(y.min(), y.max(), 40)
        hw = np.array([np.quantile(np.abs(mean[np.abs(y - t) < .05, 0]), .99) for t in yy])
        z = np.clip((.82 - np.abs(mean[:, 0]) / np.interp(y, yy, hw)) / .2, 0, 1)
        q = q * (z * z * (3 - 2 * z)).astype(np.float32)
        self.core_v = torch.tensor(q, device=dev)
        self.core = self.img(np.repeat(q[None, :, None], 3, 2))[0, 0].clamp(0, 1) * self.valid
        self.inside = (self.img(np.repeat(mask[None, :, None].astype(np.float32), 3, 2))[0, 0] > .5) & self.valid

    def _sp(self, r, c, v, shape):
        return torch.sparse_coo_tensor(np.stack([r, c]), v.astype(np.float32), shape, device=self.dev).coalesce().to_sparse_csr()

    def img(self, X):                                   # [T,N,3] -> [T,3,R,R]
        X = torch.as_tensor(np.asarray(X) if not torch.is_tensor(X) else X, dtype=torch.float32, device=self.dev)
        T = len(X)
        Y = self.to_img @ X.permute(1, 0, 2).reshape(self.n, -1)
        return Y.view(self.R, self.R, T, 3).permute(2, 3, 0, 1)

    def vtx(self, Y):                                   # [T,3,R,R] -> [T,N,3]
        T = len(Y)
        return (self.to_vtx @ Y.permute(2, 3, 0, 1).reshape(self.R ** 2, -1)).view(self.n, T, 3).permute(1, 0, 2)


# ---------------------------------------------------------------- random training motions
def rise_and_fall(T, dev, p_ramp=0.):
    """Random time course in [0,1]; with probability p_ramp it only rises (the clip ends before the peak is over)."""
    U = lambda a, b: a + (b - a) * torch.rand((), device=dev).item()
    s = lambda x: x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))
    t = torch.arange(T, device=dev).float() / (T - 1)
    if p_ramp and U(0, 1) < p_ramp:
        t0 = U(-.2, .6)
        return s((t - t0) / U(.4, 1.6))
    t0 = U(-.15, .5); tp = t0 + U(.15, .6); th = tp + U(0, .2); t1 = th + U(.15, .7)
    return s((t - t0) / (tp - t0)) * (1 - s((t - th) / (t1 - th)))


def expression_motion(fm, fields, B, T, p_zero=.1, p_ramp=.5):
    """[B,T,3,R,R] motions built from real expression displacements [n,3,R,R] of the TRAINING people: random
    size, mirrored, two mixed, or only a part of the face, so that single expressions cannot be memorised."""
    dev = fm.dev; U = lambda a, b: a + (b - a) * torch.rand((), device=dev).item()
    out = torch.zeros(B, T, 3, fm.R, fm.R, device=dev)
    inside = torch.nonzero((fm.core > .5).flatten()).squeeze(1); P = fm.xyz.reshape(3, -1)
    def pick():
        f = fields[torch.randint(len(fields), (), device=dev)].float()
        if U(0, 1) < .5:
            f = f.flip(-1) * torch.tensor([-1., 1, 1], device=dev).view(3, 1, 1)
        if U(0, 1) < .5:
            c = P[:, inside[torch.randint(len(inside), (1,), device=dev)]]; r = U(.2, .7)
            f = f * torch.exp(-.5 * ((P - c) ** 2).sum(0) / r ** 2).view(1, fm.R, fm.R)
        return f * fm.valid
    for b in range(B):
        if U(0, 1) < p_zero:
            continue
        f = pick(); f = f / f.norm(dim=0).max().clamp_min(1e-6)
        m = rise_and_fall(T, dev, p_ramp)[:, None, None, None] * f
        if U(0, 1) < .3:
            g = pick(); g = g / g.norm(dim=0).max().clamp_min(1e-6)
            m = m + U(.2, 1) * rise_and_fall(T, dev, p_ramp)[:, None, None, None] * g
        out[b] = m * float(np.exp(U(np.log(.01), np.log(.15))))
    return out


def random_motion(fm, B, T, centers=None, p_zero=.15, p_ramp=0.):
    """[B,T,3,R,R] smooth local motions: bumps that translate, contract or shear, often symmetric,
    sometimes cut by a sharp edge (lips, eyelids), rising and falling over time. 15% are zero."""
    dev, P, Nn = fm.dev, fm.xyz.reshape(3, -1), fm.nrm.reshape(3, -1)
    inside = torch.nonzero((fm.core > .5 if centers is None else centers).flatten()).squeeze(1)
    out = torch.zeros(B, T, 3, P.shape[1], device=dev)
    U = lambda a, b: a + (b - a) * torch.rand((), device=dev).item()
    for b in range(B):
        if U(0, 1) < p_zero:
            continue
        shared = None
        for _ in range(1 + int(U(0, 3))):
            c = P[:, inside[torch.randint(len(inside), (1,), device=dev)]]
            sx, sy, cut = U(.07, .35), U(.06, .30), U(0, 1) < .3
            kind, d = U(0, 1), F.normalize(torch.randn(3, 1, device=dev) * torch.tensor([[1.], [1.], [.6]], device=dev), dim=0)
            M = torch.randn(3, 3, device=dev)
            sgn = 1 if U(0, 1) < .5 else -1
            def bump(S):
                cc, dd, MM = c * S, d * S, S * M * S.T
                q = P - cc
                w = torch.exp(-.5 * ((q[0] / sx) ** 2 + (q[1] / sy) ** 2 + (q[2] / .4) ** 2))
                if cut:
                    w = w * torch.sigmoid(sgn * q[1] / .015)
                return (dd * w) if kind < .55 else (-sgn * q * w / sy) if kind < .8 else (MM @ q) * w / sy
            I = torch.ones(3, 1, device=dev)
            f = bump(I)
            if U(0, 1) < .65:
                S = I.clone(); S[0] = -1
                f = f + bump(S) * U(.5, 1.)
            f = f / (f.norm(dim=0).max() + 1e-9)
            if shared is None or U(0, 1) < .3:
                shared = rise_and_fall(T, dev, p_ramp)
            out[b] += shared[:, None, None] * f * float(np.exp(U(np.log(.008), np.log(.08))))
    return out.view(B, T, 3, fm.R, fm.R)


# ---------------------------------------------------------------- network
class Res(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.a = nn.Sequential(nn.GroupNorm(8, i) if i >= 8 else nn.Identity(), nn.SiLU(), nn.Conv3d(i, o, (1, 3, 3), padding=(0, 1, 1)),
                               nn.GroupNorm(8, o), nn.SiLU(), nn.Conv3d(o, o, (5, 1, 1), padding=(2, 0, 0)),
                               nn.GroupNorm(8, o), nn.SiLU(), nn.Conv3d(o, o, (1, 3, 3), padding=(0, 1, 1)))
        self.s = nn.Conv3d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x):
        return self.s(x) + self.a(x)


class Attn(nn.Module):
    """Attention over time at every location, then over space in every frame."""

    def __init__(self, c, h=6):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.t, self.s = nn.MultiheadAttention(c, h, batch_first=True), nn.MultiheadAttention(c, h, batch_first=True)

    def forward(self, x):
        B, C, T, H, W = x.shape
        y = x.permute(0, 3, 4, 2, 1).reshape(-1, T, C); q = self.n1(y)
        y = y + self.t(q, q, q, need_weights=False)[0]
        y = y.view(B, H * W, T, C).transpose(1, 2).reshape(-1, H * W, C); q = self.n2(y)
        y = y + self.s(q, q, q, need_weights=False)[0]
        return y.view(B, T, H, W, C).permute(0, 4, 1, 2, 3)


class MotionNet(nn.Module):
    """[B,T,3,R,R] jittery displacements (any common offset) -> clean motion relative to frame 0"""

    def __init__(self, ch=(32, 64, 128, 192)):
        super().__init__()
        self.ch = ch
        self.i = nn.Conv3d(3 + 3 + 3 + 1 + 1, ch[0], (1, 3, 3), padding=(0, 1, 1))
        self.d = nn.ModuleList([Res(a, b) for a, b in zip((ch[0],) + ch[:-1], ch)])
        self.m = nn.Sequential(Attn(ch[-1]), Res(ch[-1], ch[-1]), Attn(ch[-1]))
        self.u = nn.ModuleList([Res(a + b, b) for a, b in zip(ch[:0:-1], ch[-2::-1])])
        self.o = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv3d(ch[0], 3, 1))
        nn.init.zeros_(self.o[-1].weight); nn.init.zeros_(self.o[-1].bias)

    def forward(self, x, fm):
        B, T = x.shape[:2]
        x = (x - x.mean(1, keepdim=True)) / UNIT * fm.valid
        stat = torch.cat([fm.xyz, fm.nrm, fm.valid[None].float()])[None, None].expand(B, T, -1, -1, -1)
        tt = torch.linspace(-1, 1, T, device=x.device).view(1, T, 1, 1, 1).expand(B, T, 1, *x.shape[-2:])
        h = self.i(torch.cat([x, stat, tt], 2).transpose(1, 2))
        S = []
        for k, d in enumerate(self.d):
            h = d(h if k == 0 else F.avg_pool3d(h, (1, 2, 2)))
            S.append(h)
        h = self.m(h)
        for u, s in zip(self.u, S[-2::-1]):
            h = u(torch.cat([F.interpolate(h, scale_factor=(1, 2, 2), mode="nearest"), s], 1))
        y = self.o(h).transpose(1, 2).float()
        return (y - y[:, :1]) * UNIT * fm.core


# ---------------------------------------------------------------- data
def auto_mask(mean):
    """Rough face region: an ellipse in the frontal (x,y) plane. Replace mask.npy for a better one."""
    lo, hi = mean.min(0), mean.max(0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    return ((mean[:, 0] - c[0]) / (.78 * h[0])) ** 2 + ((mean[:, 1] - c[1]) / (.80 * h[1])) ** 2 <= 1


def read_obj(path):
    v, f = [], []
    for line in open(path):
        p = line.split()
        if p and p[0] == "v":
            v.append([float(a) for a in p[1:4]])
        elif p and p[0] == "f":
            q = [int(a.split("/")[0]) - 1 for a in p[1:]]
            f += [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]
    return np.asarray(v, np.float32), np.asarray(f, int)


def write_obj(path, V, faces):
    with open(path, "w") as h:
        h.writelines("v %.6f %.6f %.6f\n" % tuple(p) for p in V)
        h.writelines("f %d %d %d\n" % tuple(t + 1) for t in faces)


def split(S, test=None):
    """Held-out subjects: a comma separated list, "none", or by default every fifth subject."""
    names = sorted({s["subject"] for s in S})
    held = names[::5] if not test else [] if test == "none" else test.split(",")
    if set(held) - set(names):
        print("warning: unknown test subjects", sorted(set(held) - set(names)))
    return held


def load_seqs(root):
    root = Path(root)
    A = np.load(root / "frames.npy", mmap_mode="r")
    S = json.load(open(root / "index.json"))["sequences"]
    mean = np.asarray(A[[s["frames"][0] for s in S]]).mean(0)
    return A, S, mean, np.load(root / "faces.npy"), np.load(root / "mask.npy")


def load_net(path, dev):
    c = torch.load(path, map_location=dev, weights_only=False)
    net = MotionNet(tuple(c["ch"])).to(dev).eval()
    net.load_state_dict(c["state"])
    fm = FaceMap(c["mean"], c["faces"], c["mask"], c["R"], dev)
    return net, fm, c


@torch.no_grad()
def clean_motion(net, fm, A):
    """A [T,N,3] aligned sequence -> clean motion [T,N,3] relative to frame 0, clean neutral face [N,3]"""
    X = torch.as_tensor(A if torch.is_tensor(A) else np.asarray(A), dtype=torch.float32, device=fm.dev)
    X0 = X.mean(0)
    x = fm.img(X - X0)[None]
    with torch.autocast(fm.dev if fm.dev == "cpu" else "cuda", torch.bfloat16):
        y = net(x, fm)
    M = fm.vtx(y[0].float())
    return M, X0 - M.mean(0)

"""python make_demo.py demo_data        Fully synthetic sequences in the folder layout that pack.py reads.

Procedural faces (no scan data, free to share) with small expression motions hidden under the kind of errors
registered scans have: smooth jitter that is independent from frame to frame, pose and scale changes, and
an occasional failed frame. A third of the sequences contain no motion. The true motion is in truth.npz."""
import argparse
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from core import write_obj

MOTIONS = ["brow raise", "frown", "smile", "one-sided smile", "nose wrinkle", "jaw drop"]


class Face:
    def __init__(self, nx=91, ny=121):
        u, v = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
        i = np.arange(nx * ny).reshape(ny, nx)
        a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]))
        self.faces = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
        self.u, self.v = u.ravel(), v.ravel()

    def neutral(self, rng=None):
        """Height-field face; rng varies its proportions."""
        r = (lambda s: rng.normal() * s) if rng is not None else (lambda s: 0.)
        u, v = self.u, self.v
        y = v * (1 - .20 * u ** 2) - .04 * u ** 2
        w = CubicSpline([-1, -.75, -.4, 0, .4, .75, 1], [.40, .575 + r(.02), .74 + r(.02), .83, .855, .79, .67])(v)
        x = u * w
        ax = np.abs(x)
        g = lambda cx, cy, sx, sy: np.exp(-.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
        s = lambda cx, cy, sx, sy: np.exp(-.5 * (((ax - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
        z = .74 * np.sqrt(np.clip(1 - .90 * np.abs(u) ** 2.3, 0, None)) - .10 * np.clip(v - .35, 0, None) ** 2 * 1.6 - .07 * np.clip(-v - .55, 0, None) ** 1.5
        ey, ex, my = .27 + r(.012), .33 + r(.012), -.47 + r(.012)
        z += .055 * s(.27, ey + .20, .17, .055) + .02 * g(0, ey + .16, .10, .08)                      # brow ridge
        z -= (.11 + r(.01)) * s(ex - .03, ey + .01, .15, .085) + .03 * s(.13, ey + .02, .05, .08)     # socket
        z += .075 * s(ex, ey, .095, .058)                                                            # eyeball
        lid = ey - .018 + .012 * (1 - ((ax - ex) / .12) ** 2)
        in_eye = 1 / (1 + np.exp((np.abs(ax - ex) - .115) / .012))
        z -= .022 * np.exp(-.5 * ((y - lid) / .011) ** 2) * in_eye                                    # lid slit
        z -= .014 * np.exp(-.5 * ((y - lid - .062 + .02 * ((ax - ex) / .12) ** 2) / .011) ** 2) * in_eye   # crease
        t = np.clip((ey + .10 - y) / (ey + .10 + .16), 0, 1)                                          # nose
        ridge = (t ** 1.25) * 1 / (1 + np.exp(-(y + .185) / .024))
        z += (.235 + r(.02)) * ridge * np.exp(-.5 * (x / (.048 + .040 * t)) ** 2)
        z += .050 * g(0, -.120, .062 + r(.004), .058)
        z += .060 * s(.100 + r(.006), -.145, .040, .046) - .030 * s(.050, -.205, .024, .018)
        z += (.045 + r(.012)) * s(.46, .02, .15, .13)                                                # cheeks
        fold = .13 + .17 * np.clip((-.13 - y) / .36, 0, 1)
        z -= .010 * np.exp(-.5 * ((ax - fold) / .035) ** 2) / (1 + np.exp((np.abs(y + .31) - .13) / .03))
        z += .045 * g(0, my + .02, .22, .11)                                                         # mouth
        cup = my + .036 - .006 * np.exp(-.5 * (x / .03) ** 2) - .16 * x ** 2
        z += (.040 + r(.006)) * np.exp(-.5 * ((y - cup) / .024) ** 2) * np.exp(-(ax / .19) ** 4)
        z += (.050 + r(.006)) * np.exp(-.5 * ((y - my + .042 - .35 * x ** 2) / .029) ** 2) * np.exp(-(ax / .165) ** 4)
        z -= .038 * np.exp(-.5 * ((y - my - .010 * np.cos(x / .06)) / .0095) ** 2) * np.exp(-(ax / .215) ** 6)
        z -= .018 * s(.225, my, .025, .03) + .007 * g(0, -.33, .03, .05)
        z -= .030 * g(0, my - .135, .15, .035)
        z += (.070 + r(.012)) * g(0, -.80, .15, .11)
        V = np.stack([x, y, z], 1)
        return V * (1 + np.array([r(.02), r(.02), r(.03)]))

    def motion(self, V, name):
        """Displacement field with largest length 1."""
        x, y = V[:, 0], V[:, 1]
        G = lambda cx, cy, sx, sy: np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
        d = np.zeros_like(V)
        for s in (-1, 1):
            if name == "brow raise": w = G(s * .28, .50, .24, .15); d[:, 1] += w; d[:, 2] += .15 * w
            elif name == "frown": w = G(s * .17, .46, .16, .13); d[:, 1] -= .8 * w; d[:, 0] -= .6 * s * w
            elif name == "nose wrinkle": w = G(s * .11, .0, .12, .16); d[:, 1] += w; d[:, 2] += .3 * w
            elif name == "smile" or (name == "one-sided smile" and s == 1):
                w = G(s * .26, -.45, .17, .15); d[:, 0] += .75 * s * w; d[:, 1] += .75 * w; d[:, 2] -= .3 * w
                c = G(s * .42, -.10, .17, .15); d[:, 1] += .35 * c; d[:, 2] += .3 * c
        if name == "jaw drop":
            w = np.exp(-(x / .50) ** 4) / (1 + np.exp((y + .485) / .012)); d[:, 1] -= w; d[:, 2] -= .35 * w
        return d / np.linalg.norm(d, axis=1).max()


def smooth_noise(V, rng, rms, n=26, size=.17):
    """One frame of registration jitter: random smooth bumps, partly sliding along the surface."""
    out = np.zeros_like(V)
    for _ in range(n):
        c = V[rng.integers(len(V))]
        out += np.exp(-((V - c) ** 2).sum(1) / (2 * (size * rng.uniform(.5, 1.6)) ** 2))[:, None] * rng.normal(size=3)
    return out * rms / np.sqrt((out ** 2).sum(1).mean())


def bump(T, rng):
    """Rise and fall between 0 and 1."""
    t = np.arange(T) / (T - 1)
    a, b, c = rng.uniform(.1, .22), rng.uniform(.42, .58), rng.uniform(.8, .95)
    s = lambda q: np.sin(np.clip(q, 0, 1) * np.pi / 2) ** 2
    return s((t - a) / (b - a)) * (1 - s((t - b) / (c - b)))


def sequence(face, V, rng, name, amp, T=20, jitter=.010, bad=False):
    """-> observed frames [T,N,3], true motion [T,N,3] of the face with neutral shape V"""
    M = np.zeros((T,) + V.shape) if name is None else bump(T, rng)[:, None, None] * face.motion(V, name) * amp
    X = []
    for t in range(T):
        Y = V + M[t] + smooth_noise(V, rng, jitter)
        if bad and t == T // 3:
            Y = Y + smooth_noise(V, rng, .12)
        a = rng.normal(size=3) * .02
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        X.append((Y @ (np.eye(3) + K).T) * (1 + rng.normal() * .03) + rng.normal(size=3) * .02)
    return np.array(X), M


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out"); p.add_argument("--subjects", type=int, default=15); p.add_argument("--per_subject", type=int, default=3)
    p.add_argument("--frames", type=int, default=20); p.add_argument("--amp", type=float, default=.03, help="largest motion, half face height = 1")
    a = p.parse_args()
    face, rng, truth, n_seq = Face(), np.random.default_rng(0), {}, 0
    for i in range(a.subjects):
        V = face.neutral(rng)
        for j in range(a.per_subject):
            motion = None if j % 3 == 2 else MOTIONS[(2 * i + j) % len(MOTIONS)]
            X, M = sequence(face, V, rng, motion, a.amp * rng.uniform(.7, 1.3), a.frames, bad=j == 1)
            name = f"P{i:02d}_{j}_{(motion or 'still').replace(' ', '-')}"
            d = Path(a.out) / f"P{i:02d}" / name
            d.mkdir(parents=True, exist_ok=True)
            for t, Y in enumerate(X):
                write_obj(d / f"{t:04d}.obj", Y, face.faces)
            truth[name], truth[name + "/neutral"] = M.astype(np.float32), V.astype(np.float32)
            n_seq += 1
    np.savez_compressed(Path(a.out) / "truth.npz", **truth)
    print(f"{n_seq} sequences, {len(V)} vertices ->", a.out)

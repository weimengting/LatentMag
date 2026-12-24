import numpy as np, torch
from clean import align, fit, jitter_only
from core import FaceMap, MotionNet, UNIT, auto_mask, clean_motion, random_motion, read_obj, write_obj
from make_demo import Face, MOTIONS, sequence

face = Face(61, 81)
V = face.neutral()
fm = FaceMap(V, face.faces, auto_mask(V), 32)


def test_similarity_fit_and_robust_alignment():
    a = .3
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Y = 1.2 * V @ R + [.1, -.2, .3]
    s, Q, t = fit(V, Y)
    assert np.allclose(s * V @ Q + t, Y)
    moved = V + .05 * face.motion(V, "smile")                  # a local motion must not drive the pose
    assert np.linalg.norm(align(moved, V) - moved, axis=1).max() < .004


def test_jitter_only_removes_smooth_motion_and_keeps_jitter_size():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(18, 4000, 3)) * .01
    ramp = np.linspace(0, 1, 18)[:, None, None] ** 2 * .3
    assert abs(jitter_only(J, 1.5).std() / .01 - 1) < .02
    assert jitter_only(J + ramp, 1.5).std() < .013


def test_face_map_round_trip():
    M = torch.tensor(.03 * face.motion(V, "smile"), dtype=torch.float32)
    back = fm.vtx(fm.img(M[None]))[0]
    keep = fm.core_v > .5
    assert (back - M)[keep].norm() / M[keep].norm() < .2


def test_random_motion_starts_small_and_is_bounded():
    torch.manual_seed(0)
    M = random_motion(fm, 8, 12)
    assert M.shape == (8, 12, 3, 32, 32) and torch.isfinite(M).all() and M.norm(dim=2).max() < .3


def test_network_ignores_common_offset_and_frame_zero_is_reference():
    torch.manual_seed(0)
    net = MotionNet((8, 16, 24, 48)).eval()
    torch.nn.init.normal_(net.o[-1].weight, std=.1)
    x = torch.randn(1, 9, 3, 32, 32) * UNIT
    with torch.no_grad():
        y, z = net(x, fm), net(x + .05, fm)
    assert torch.allclose(y, z, atol=1e-5) and y[:, 0].abs().max() == 0 and y.abs().max() > 0


def test_clean_motion_accepts_any_length():
    net = MotionNet((8, 16, 24, 48)).eval()
    for T in (6, 13):
        X, _ = sequence(face, V, np.random.default_rng(0), "frown", .03, T)
        M, base = clean_motion(net, fm, X)
        assert M.shape == X.shape and base.shape == V.shape


def test_demo_motions_and_obj_io(tmp_path):
    for m in MOTIONS:
        assert np.isclose(np.linalg.norm(face.motion(V, m), axis=1).max(), 1)
    write_obj(tmp_path / "a.obj", V, face.faces)
    W, F = read_obj(tmp_path / "a.obj")
    assert np.allclose(W, V, atol=1e-5) and np.array_equal(F, face.faces)

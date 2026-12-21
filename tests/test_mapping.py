import json

import numpy as np
import pytest

from xmaslights import Layout, Project
from xmaslights.cli import main
from xmaslights.layout import Status
from xmaslights.mapping import geometry as G
from xmaslights.mapping.codes import Codebook, bits_needed
from xmaslights.mapping.decode import View, apply_transform, decode_frames, decode_video, fit_transform, vote_shift
from xmaslights.mapping.detect import detect_peaks
from xmaslights.mapping.fill import fill, wire_spacing
from xmaslights.mapping.orient import fit_cone
from xmaslights.mapping.pipeline import build_layout, decode_project, load_views, sequence_for, solve_project
from xmaslights.mapping.sequence import Sequence
from xmaslights.mapping.solve import SolveError, solve
from xmaslights.sim.camera import TreeCamera, arc_of_views, project, write_video

SIZE = (540, 960)  # small portrait frames keep these tests quick


# ---------------------------------------------------------------- flash code
@pytest.mark.parametrize("n", [1, 2, 7, 50, 76, 77, 250, 500, 800])
def test_codebook_properties(n):
    cb = Codebook.build(n)
    M = cb.matrix
    assert cb.n_bits == bits_needed(n) and M.shape == (n, cb.n_bits)
    assert (M.sum(axis=1) == cb.weight).all(), "every LED is lit in exactly half the slots"
    assert len(set(cb.words)) == n
    lit = M.sum(axis=0)
    assert lit.max() - lit.min() <= 1, "the same number of LEDs is lit in every slot"
    full = (1 << cb.n_bits) - 1
    for i in range(0, n - 1, 2):
        assert cb.words[i] ^ cb.words[i + 1] == full, "wire neighbours 2k and 2k+1 are never lit together"
    if n <= 250:
        W = np.array(cb.words, np.int64)
        d = np.array([[bin(int(a ^ b)).count("1") for b in W] for a in W])
        np.fill_diagonal(d, 99)
        assert d.min() >= 4, "no single misread slot can turn one LED's word into another's"


def test_codebook_decoding_repairs_doubt_and_refuses_nonsense():
    cb = Codebook.build(500)
    rng = np.random.default_rng(0)
    for i in rng.integers(0, 500, 150):
        f = cb.matrix[i].astype(float)
        assert cb.decode(f) == (i, 1.0)
        g = f.copy(); g[rng.integers(16)] = 0.5
        assert cb.decode(g)[0] == i, "one doubtful slot is filled in from the weight rule"
        g = f.copy(); b = int(rng.integers(16)); g[b] = 1 - g[b]
        assert cb.decode(g)[0] == -1, "a confidently wrong slot is refused, never decoded as another LED"
        g = f.copy(); g[rng.choice(16, 3, replace=False)] = np.nan
        assert cb.decode(g)[0] == -1, "three unknown slots are too many"
    for _ in range(400):
        i, j = rng.choice(500, 2, replace=False)
        assert cb.decode((cb.matrix[i] | cb.matrix[j]).astype(float))[0] == -1, "two LEDs seen as one blob are refused"
    assert Codebook.from_dict(json.loads(json.dumps(cb.to_dict()))) == cb
    with pytest.raises(ValueError):
        Codebook.build(20000)


def test_sequence_timeline():
    seq = Sequence.for_leds(500)
    assert seq.n_slots == 18 and seq.cycle_s == pytest.approx(3.6)
    assert seq.lit(0).all() and not seq.lit(1).any() and seq.lit(2).sum() == 250
    assert [seq.slot_at(t) for t in (0, 0.19, 0.2, 0.41, 3.59, 3.6, 7.25)] == [0, 0, 1, 2, 17, 0, 0]
    assert seq.frame(0)[:, 1].min() == 255 and seq.frame(0)[:, 0].max() == 0 and seq.frame(1).max() == 0
    assert Sequence.from_dict(json.loads(json.dumps(seq.to_dict()))) == seq
    assert Sequence.for_leds(76).n_slots == 14


# ------------------------------------------------------------------ detector
def _blob_image(spots, size=(400, 300), gain=1.0, noise=2.0, seed=0):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w), 30.0, np.float32)
    for x, y, amp, sigma in spots:
        img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma * sigma))
    img = img * gain + np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_detector_locates_unclipped_and_clipped_spots_to_sub_pixel():
    spots = [(50.3, 40.7, 120, 2.0), (120.6, 90.2, 800, 2.5), (200.1, 150.9, 3000, 3.0), (300.5, 60.4, 60, 1.5), (333.3, 222.2, 5000, 6.0)]
    xy, amp = detect_peaks(_blob_image(spots))
    assert len(xy) == len(spots)
    for x, y, _a, _s in spots:
        d = np.linalg.norm(xy - [x, y], axis=1).min()
        assert d < 0.6, f"spot at ({x}, {y}) found {d:.2f} px away"


def test_detector_separates_touching_clipped_discs_and_ignores_flat_areas():
    two = _blob_image([(100.0, 100.0, 4000, 3.0), (112.0, 100.0, 4000, 3.0)])  # clipped radius ~9 px each: they overlap
    xy, _ = detect_peaks(two)
    assert len(xy) == 2, "two discs, not one merged blob"
    xs = sorted(float(x) for x in xy[:, 0])
    # overlapping clipped discs pull each other's apparent centre inwards a little; within 1.5 px is fine
    assert abs(xs[0] - 100.0) < 1.5 and abs(xs[1] - 112.0) < 1.5 and np.abs(xy[:, 1] - 100.0).max() < 0.5
    assert len(detect_peaks(np.full((200, 300), 255, np.uint8))[0]) == 0
    assert len(detect_peaks(np.zeros((200, 300), np.uint8))[0]) == 0
    noise = np.clip(np.random.default_rng(1).normal(40, 3, (300, 400)), 0, 255).astype(np.uint8)
    assert len(detect_peaks(noise)[0]) == 0
    lamp = _blob_image([(150.0, 150.0, 6000, 25.0)])  # a big lamp: one spot at its middle, not a ring of them
    xy, _ = detect_peaks(lamp)
    assert len(xy) == 1 and np.linalg.norm(xy[0] - [150, 150]) < 2.0


# ------------------------------------------------------------- registration
def test_fit_transform_recovers_motion_and_rejects_outliers():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 800, (120, 2))
    a = np.radians(2.0)
    H = np.array([[np.cos(a), -np.sin(a), 12.0], [np.sin(a), np.cos(a), -7.0], [1e-5, -2e-5, 1.0]])
    dst = apply_transform(H, src) + rng.normal(0, 0.2, src.shape)
    dst[:10] += rng.uniform(20, 60, (10, 2))
    est, inl = fit_transform(src, dst, "auto")
    assert inl[10:].mean() > 0.95 and inl[:10].sum() == 0
    assert np.abs(apply_transform(est, src[10:]) - apply_transform(H, src[10:])).max() < 0.5
    sim, _ = fit_transform(src[10:14], dst[10:14], "auto")  # only four points: falls back to a simpler model
    assert np.abs(apply_transform(sim, src[10:14]) - dst[10:14]).max() < 2.0


def test_vote_shift_finds_a_large_jump_among_clutter():
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 600, (150, 2))
    moved = pts[rng.random(150) < 0.5] + [23.4, -31.7] + rng.normal(0, 0.3, (int((rng.random(150) < 0.5).sum()) or 1, 2))[:1] * 0
    moved = np.vstack([moved, rng.uniform(0, 600, (30, 2))])
    shift, votes = vote_shift(pts, moved, radius=60)
    assert np.abs(shift - [23.4, -31.7]).max() < 0.5 and votes > 40
    assert vote_shift(np.zeros((0, 2)), pts)[1] == 0


# ------------------------------------------------------------------- decoder
@pytest.fixture(scope="module")
def rig():
    tree = Layout.synthetic_tree(76, [38, 38], seed=5)
    return {
        "tree": tree,
        "seq": Sequence.for_leds(76),
        "cam": TreeCamera(tree, seed=5),
        "poses": arc_of_views(tree, 4, seed=5, size=SIZE, arc_deg=90),
    }


def _clip(rig, view, seconds=4.6, **kw):
    frames, poses = [], {}
    for k, (t, frame, pose) in enumerate(rig["cam"].clip(rig["poses"][view], rig["seq"], seconds=seconds, view_id=view, with_pose=True, **kw)):
        frames.append((k, t, frame, 1.0))
        poses[k] = pose
    return frames, poses


def _check_view(rig, view: View, poses, min_share=0.55):
    truth, _ = project(rig["tree"].xyz, poses[view.ref_frame])
    err = np.linalg.norm(view.xy - truth[view.leds], axis=1)
    assert (err > 4).sum() == 0, f"misplaced LEDs: {view.leds[err > 4]} off by {err[err > 4]}"
    assert np.median(err) < 0.6
    visible = int((rig["cam"].visibility(rig["poses"][view.index if False else 0], 0) > 0.05).sum())
    assert len(view.leds) >= min_share * visible, f"only {len(view.leds)} of ~{visible} visible LEDs identified"
    assert len(set(view.leds.tolist())) == len(view.leds)


@pytest.mark.parametrize("motion", ["still", "hand", "jitter"])
def test_decoder_identifies_leds_without_mistakes(rig, motion):
    kw = {"still": dict(shake_deg=0, sway_deg=0, drift_deg=0), "hand": dict(shake_deg=0.05, sway_deg=0.3, drift_deg=0.8),
          "jitter": dict(shake_deg=0.3, sway_deg=0.5, drift_deg=1.5)}[motion]
    frames, poses = _clip(rig, 1, **kw)
    (view,) = decode_frames(lambda: iter(frames), rig["seq"], source=motion)
    _check_view(rig, view, poses)
    assert view.stats["frames_lost"] <= 0.15 * view.stats["frames"]
    assert abs(view.stats.get("slot_ms_measured", 200.0) - 200.0) < 4.0
    assert view.size == SIZE


def test_decoder_copes_with_drifting_exposure_slow_clock_and_laggy_leds(rig):
    cam = TreeCamera(rig["tree"], seed=5, exposure_drift=1.5)
    frames, poses = [], {}
    for k, (t, frame, pose) in enumerate(cam.clip(rig["poses"][2], rig["seq"], seconds=6.6, view_id=2, with_pose=True,
                                                 clock_skew=-0.03, latency_ms=70.0)):
        frames.append((k, t, frame, 1.0))
        poses[k] = pose
    (view,) = decode_frames(lambda: iter(frames), rig["seq"])
    truth, _ = project(rig["tree"].xyz, poses[view.ref_frame])
    assert (np.linalg.norm(view.xy - truth[view.leds], axis=1) > 4).sum() == 0 and len(view.leds) > 25
    assert view.stats["slot_ms_measured"] == pytest.approx(200.0 / 0.97, abs=3.0), "the slower rhythm was measured, not assumed"


def test_decoder_with_a_window_behind_the_tree(rig):
    plane, normal = np.array([0.0, 1.8, 0.0]), np.array([0.0, 1.0, 0.0])
    cam = TreeCamera(rig["tree"], seed=5, mirror=(plane, normal, 0.3))
    frames, poses = [], {}
    for k, (t, frame, pose) in enumerate(cam.clip(rig["poses"][1], rig["seq"], seconds=4.6, view_id=1, with_pose=True)):
        frames.append((k, t, frame, 1.0))
        poses[k] = pose
    (view,) = decode_frames(lambda: iter(frames), rig["seq"])
    xyz = rig["tree"].xyz.astype(float)
    mirrored = xyz - 2.0 * ((xyz - plane) @ normal)[:, None] * normal[None, :]
    direct, _ = project(xyz, poses[view.ref_frame])
    ghost, _ = project(mirrored, poses[view.ref_frame])
    d_direct = np.linalg.norm(view.xy - direct[view.leds], axis=1)
    d_ghost = np.linalg.norm(view.xy - ghost[view.leds], axis=1)
    # Every position is real light from the right LED: either the LED itself or its reflection, never noise.
    assert (np.minimum(d_direct, d_ghost) > 4).sum() == 0
    assert len(set(view.leds.tolist())) == len(view.leds)
    in_plain_sight = cam.visibility(rig["poses"][1], 1)[view.leds] > 0.5
    assert (d_direct[in_plain_sight] < 4).mean() > 0.85, "LEDs in plain sight are nearly always reported at the LED"
    assert len(view.alternates) > 0, "when both were decodable, the reflection is kept only as a second choice"
    # (LEDs hidden by the tree but visible in the glass are reported at the reflection; the wire check in the
    #  fill step is what removes those, see test_fill_drops_a_run_of_reflections.)


def test_decoder_reports_clips_it_cannot_use(rig):
    frames, _ = _clip(rig, 0, seconds=2.0)  # shorter than one cycle
    assert decode_frames(lambda: iter(frames), rig["seq"]) == []
    frames, _ = _clip(rig, 0)
    other = Sequence.for_leds(500)  # decoding with the wrong code must not invent LEDs
    views = decode_frames(lambda: iter(frames), other)
    assert sum(len(v.leds) for v in views) <= 2
    black = [(k, k / 30.0, np.zeros((SIZE[1], SIZE[0], 3), np.uint8), 1.0) for k in range(120)]
    views = decode_frames(lambda: iter(black), rig["seq"])
    assert sum(len(v.leds) for v in views) == 0


def test_one_recording_with_two_stops_gives_two_viewpoints(rig):
    a, _ = _clip(rig, 0)
    b, _ = _clip(rig, 3)
    joined = a + [(len(a) + k, a[-1][1] + (k + 1) / 30.0, f, s) for k, (_i, _t, f, s) in enumerate(b)]
    views = decode_frames(lambda: iter(joined), rig["seq"])
    assert len(views) == 2 and all(len(v.leds) > 25 for v in views)
    assert views[0].time_range[1] < views[1].time_range[0]


def test_decoding_a_real_video_file_and_saving_the_result(rig, tmp_path):
    path = tmp_path / "spot.mp4"
    frames = list(rig["cam"].clip(rig["poses"][1], rig["seq"], seconds=4.6, view_id=1, shake_deg=0, sway_deg=0, drift_deg=0))
    assert write_video(path, frames) == len(frames)
    seen = []
    (view,) = decode_video(path, rig["seq"], progress=seen.append, ref_dir=tmp_path / "refs")
    truth, _ = project(rig["tree"].xyz, rig["poses"][1])
    err = np.linalg.norm(view.xy - truth[view.leds], axis=1)
    assert (err > 4).sum() == 0 and len(view.leds) > 30 and view.source == "spot.mp4"
    assert (tmp_path / "refs" / "spot_view0.jpg").stat().st_size > 2000 and any("identified" in m for m in seen)
    again = View.load(view.save(tmp_path / "v.json"))
    assert (again.leds == view.leds).all() and np.allclose(again.xy, view.xy, atol=0.01) and again.size == view.size
    with pytest.raises(FileNotFoundError):
        decode_video(tmp_path / "missing.mp4", rig["seq"])


# ------------------------------------------------------------------ geometry
def test_relative_pose_and_pnp_survive_wrong_matches():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 3)) * [1, 1, 1.5] + [0, 0, 6]
    R2 = G.rodrigues([0.05, -0.5, 0.03])
    c2 = np.array([2.5, 0.2, 0.4])
    t2 = -R2 @ c2
    noise = 0.5 / 1400
    x1 = G.project_normalized(np.eye(3), np.zeros(3), X) + rng.normal(0, noise, (300, 2))
    x2 = G.project_normalized(R2, t2, X) + rng.normal(0, noise, (300, 2))
    bad = rng.choice(300, 30, replace=False)
    x2[bad] += rng.uniform(-0.2, 0.2, (30, 2))
    R, t, Xr, inl = G.relative_pose(x1, x2, 2.5 / 1400, rng=rng)
    assert np.degrees(np.linalg.norm(G.rotvec(R @ R2.T))) < 0.3
    assert inl.sum() >= 262 and (~inl[bad]).sum() >= 27
    assert np.median(np.linalg.norm(Xr[inl] * np.linalg.norm(t2) - X[inl], axis=1)) < 0.03
    Rp, tp, inlp = G.ransac_pnp(X, x2, 3.0 / 1400, rng=rng)
    assert np.degrees(np.linalg.norm(G.rotvec(Rp @ R2.T))) < 0.2 and np.linalg.norm(-Rp.T @ tp - c2) < 0.03
    assert (~inlp[bad]).sum() >= 28
    assert G.relative_pose(x1[:7], x2[:7], 0.01)[0] is None and G.ransac_pnp(X[:5], x2[:5], 0.01)[0] is None


def test_rotation_vectors_round_trip():
    rng = np.random.default_rng(1)
    for angle in (1e-10, 1e-4, 0.3, 2.0, np.pi - 1e-8, 3.1):
        for _ in range(20):
            r = rng.normal(size=3)
            r = r / np.linalg.norm(r) * angle
            R = G.rodrigues(r)
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.allclose(G.rodrigues(G.rotvec(R)), R, atol=1e-6)


# --------------------------------------------------------------------- solve
def _ideal_views(tree, poses, cam, rng, share=0.75, wrong=0.02, noise=0.4):
    views = []
    for v, pose in enumerate(poses):
        vis = cam.visibility(pose, v)
        uv, _ = project(tree.xyz, pose)
        leds = np.flatnonzero((vis > 0.05) & (rng.random(tree.n) < share))
        xy = uv[leds] + rng.normal(0, noise, (len(leds), 2))
        k = rng.random(len(leds)) < wrong
        xy[k] += rng.uniform(-150, 150, (int(k.sum()), 2))
        views.append(View("ideal", v, pose.size, leds, xy, np.ones(len(leds)), np.full(len(leds), 200.0), 0, (0.0, 8.0)))
    return views


def _shape_error(est: dict, truth: np.ndarray):
    leds = sorted(est)
    A = np.array([est[i] for i in leds])
    B = truth[leds]
    ma, mb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    d = np.sign(np.linalg.det(U @ Vt))
    R = (U @ np.diag([1, 1, d]) @ Vt).T
    s = (S * [1, 1, d]).sum() / ((A - ma) ** 2).sum()
    return np.linalg.norm(((A - ma) @ R.T) * s + mb - B, axis=1), d


@pytest.mark.parametrize("count,arc", [(5, 90), (3, 60), (2, 40), (8, 300)])
def test_solver_recovers_shape_and_lens(count, arc):
    rng = np.random.default_rng(count)
    tree = Layout.synthetic_tree(300, [150, 150], seed=count)
    poses = arc_of_views(tree, count, arc_deg=arc, seed=count)
    views = _ideal_views(tree, poses, TreeCamera(tree, seed=count), rng)
    rec = solve(views, seed=0)
    assert len(rec.cams) == count
    err, handed = _shape_error(rec.points, tree.xyz)
    assert handed > 0, "the reconstruction must not be a mirror image"
    assert np.median(err) < (0.02 if count == 2 else 0.006)
    assert np.percentile(err, 95) < (0.06 if count == 2 else 0.02)
    assert abs(rec.fov_deg - 69.0) < (6.0 if count == 2 else 1.0)
    seen_twice = sum(1 for led in range(300) if sum(led in set(v.leds.tolist()) for v in views) >= 2)
    assert len(rec.points) > 0.9 * seen_twice


def test_solver_explains_why_it_cannot_solve():
    tree = Layout.synthetic_tree(100, seed=1)
    poses = arc_of_views(tree, 2, seed=1)
    rng = np.random.default_rng(0)
    views = _ideal_views(tree, poses, TreeCamera(tree, seed=1), rng)
    with pytest.raises(SolveError, match="at least two"):
        solve(views[:1])
    views[1].leds = views[1].leds + 0  # same LEDs but from one view only a handful
    few = View("x", 1, views[1].size, views[1].leds[:5], views[1].xy[:5], np.ones(5), np.ones(5), 0, (0, 1))
    with pytest.raises(SolveError, match="in common"):
        solve([views[0], few])


def test_known_field_of_view_is_respected():
    tree = Layout.synthetic_tree(200, seed=2)
    poses = arc_of_views(tree, 3, seed=2, fov_deg=55.0)
    views = _ideal_views(tree, poses, TreeCamera(tree, seed=2), np.random.default_rng(2), wrong=0.0)
    assert solve(views, fov_deg=55.0).fov_deg == pytest.approx(55.0)
    assert abs(solve(views).fov_deg - 55.0) < 2.0, "and it is found without being told"


# ------------------------------------------------------------ orient and fill
def test_layout_comes_out_upright_facing_the_cameras():
    rng = np.random.default_rng(3)
    tree = Layout.synthetic_tree(400, [200, 200], seed=3)
    poses = arc_of_views(tree, 5, arc_deg=90, seed=3)
    views = _ideal_views(tree, poses, TreeCamera(tree, seed=3), rng)
    result = build_layout(views, 400, [200, 200])
    lay = result.layout
    assert lay.n == 400 and lay.kind == "mapped" and lay.z.min() == pytest.approx(0.0, abs=1e-6)
    measured = lay.status == int(Status.TRIANGULATED)
    assert measured.sum() > 280 and result.report["counts"]["triangulated"] == int(measured.sum())
    A, B = lay.xyz[measured].astype(float), tree.xyz[measured].astype(float)
    ma, mb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = (U @ Vt).T
    assert np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) < 3.0, "up is within 3 degrees"
    assert abs(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) < 6.0, "the viewer's side is -y"
    assert 0.85 < S.sum() / ((A - ma) ** 2).sum() < 1.15, "widest radius is about 1"
    assert np.linalg.norm((mb - ma)[:2]) < 0.25, "the trunk is near the z axis"
    err = np.linalg.norm(lay.xyz - tree.xyz, axis=1)
    assert np.median(err[measured]) < 0.25
    cams = lay.meta["cameras"]
    assert len(cams) == 5 and all(c["position"][1] < 0 for c in cams), "cameras end up on the -y side"
    assert result.report["orientation"]["trunk_from"] == "the tree's outline in each view"


def test_cone_fit_finds_the_axis():
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 3, 500)
    a = rng.uniform(-2.0, 2.0, 500)  # only 230 degrees of the surface
    r = (3.2 - z) * 0.3 * (1 + rng.normal(0, 0.03, 500))
    P = np.column_stack([0.7 + r * np.cos(a), -0.4 + r * np.sin(a), z])
    cone = fit_cone(P)
    assert cone["ok"] and np.linalg.norm(cone["xy"] - [0.7, -0.4]) < 0.03 and 200 < cone["coverage_deg"] < 240
    assert fit_cone(P[:5]) is None


def test_fill_places_unseen_leds_along_the_wire():
    # a strand going once round a cylinder of radius 1; LEDs 10..29 (the far side) were not seen
    n = 40
    ang = np.linspace(-np.pi / 2 + 0.3, 3 * np.pi / 2 - 0.3, n)
    truth = np.column_stack([np.cos(ang), np.sin(ang), np.linspace(0.5, 0.9, n)])
    known = {i: truth[i] for i in list(range(0, 10)) + list(range(30, 40))}
    xyz, status, conf, notes = fill(n, [n], known)
    hidden = np.arange(10, 30)
    assert (status[hidden] == int(Status.INTERPOLATED)).all() and (status[:10] == int(Status.TRIANGULATED)).all()
    err = np.linalg.norm(xyz[hidden] - truth[hidden], axis=1)
    assert err.max() < 0.12, "the gap is bridged round the back, where the wire must be"
    assert np.hypot(xyz[hidden, 0], xyz[hidden, 1]).min() > 0.9, "not straight through the trunk"
    assert conf[hidden].max() < conf[:10].min()
    # a short gap with a taut wire is bridged straight
    line = np.column_stack([np.linspace(0, 0.9, 10) * 0 + 1.0, np.linspace(-0.4, 0.4, 10), np.full(10, 1.0)])
    known = {i: line[i] for i in (0, 1, 2, 3, 6, 7, 8, 9)}
    xyz, status, _, _ = fill(10, [10], known)
    assert np.abs(xyz[[4, 5]] - line[[4, 5]]).max() < 0.05


def test_fill_never_carries_positions_across_strands_and_drops_impossible_points():
    n = 20
    a = np.column_stack([np.linspace(0, 1, 10), np.zeros(10), np.zeros(10)])
    b = np.column_stack([np.linspace(0, 1, 10), np.zeros(10), np.full(10, 2.0)])
    truth = np.vstack([a, b])
    known = {i: truth[i] for i in range(n) if i not in (8, 9, 10, 11)}
    known[4] = truth[4] + [0, 3.0, 0]  # a wild position between good neighbours
    xyz, status, conf, notes = fill(n, [10, 10], known, tree_like=False)
    assert xyz[9, 2] < 0.5 and xyz[10, 2] > 1.5, "LED 9 stays with strand 1 and LED 10 with strand 2"
    assert status[9] == status[10] == int(Status.EXTRAPOLATED)
    assert status[4] == int(Status.INTERPOLATED) and np.linalg.norm(xyz[4] - truth[4]) < 0.05
    assert any("inconsistent" in note for note in notes)
    assert wire_spacing({i: truth[i] for i in range(10)}, [(0, 10)]) == pytest.approx(1 / 9, rel=0.01)


def test_fill_drops_a_run_of_reflections():
    # a strand spiralling up a cone; LEDs 30..41 were only seen in a window, so they sit behind the glass
    n = 80
    u = np.arange(n) / (n - 1)
    ang = 2 * np.pi * 3.0 * u
    rad = 1.0 - 0.8 * u
    truth = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), 2.5 * u])
    known = {i: truth[i].copy() for i in range(n)}
    for i in range(30, 42):
        known[i][1] = 2 * 1.8 - known[i][1]  # mirrored in the plane y = 1.8
    xyz, status, conf, notes = fill(n, [n], known)
    ghosts = np.arange(30, 42)
    assert (status[ghosts] != int(Status.TRIANGULATED)).all(), "the reflected run is not trusted"
    assert (status[np.r_[0:30, 42:80]] == int(Status.TRIANGULATED)).all(), "and nothing real is thrown away"
    assert np.linalg.norm(xyz[ghosts] - truth[ghosts], axis=1).max() < 0.2, "they are re-placed along the wire instead"
    assert any("inconsistent" in note for note in notes)


def test_fill_uses_a_single_sighting_to_pin_depth():
    line = np.column_stack([np.linspace(-0.5, 0.5, 11), np.full(11, -1.0), np.full(11, 1.0)])
    known = {i: line[i] for i in range(11) if i != 5}
    truth5 = line[5] + [0.0, 0.25, 0.1]  # the wire bulges here; interpolation alone would miss it
    cam = np.array([0.0, -6.0, 1.0])
    ray = (truth5 - cam) / np.linalg.norm(truth5 - cam)
    xyz, status, conf, _ = fill(11, [11], known, single={5: (cam, ray)}, tree_like=False)
    assert status[5] == int(Status.SINGLE_VIEW)
    off_ray = np.linalg.norm(np.cross(xyz[5] - cam, ray))
    assert off_ray < 1e-6, "the LED sits exactly on its line of sight"
    assert np.linalg.norm(xyz[5] - truth5) < np.linalg.norm(line[5] - truth5)


# ------------------------------------------------------ whole job, via files
def test_videos_to_layout_end_to_end(rig, tmp_path, capsys):
    assert main(["init", str(tmp_path), "--sim", "--leds", "76", "--strands", "38,38"]) == 0
    proj = Project.load(tmp_path)
    assert sequence_for(proj) == rig["seq"]
    for v in (0, 1, 2, 3):
        frames = list(rig["cam"].clip(rig["poses"][v], rig["seq"], seconds=4.6, view_id=v))
        write_video(proj.captures_dir / f"spot{v}.mp4", frames)
    (proj.captures_dir / "notes.txt").write_text("not a video")
    capsys.readouterr()
    assert main(["-C", str(tmp_path), "map", "run"]) == 0
    out = capsys.readouterr().out
    assert "measured from two or more viewpoints" in out and "field of view" in out
    lay = Project.load(tmp_path).load_layout()
    assert lay.kind == "mapped" and lay.n == 76 and lay.strands == [38, 38]
    measured = lay.status == int(Status.TRIANGULATED)
    assert measured.sum() >= 45
    err, handed = _shape_error({i: lay.xyz[i] for i in np.flatnonzero(measured)}, rig["tree"].xyz)
    assert handed > 0 and np.median(err) < 0.01 and err.max() < 0.08, "no LED is misidentified or badly placed"
    report = json.loads((proj.captures_dir / "report.json").read_text())
    assert sum(1 for v in report["views"] if v["used"]) == 4 and abs(report["fov_deg"] - 69.0) < 4.0
    # second run reuses the decoded videos; status and export work
    assert len(load_views(proj)) == 4
    assert main(["-C", str(tmp_path), "map", "run"]) == 0
    assert "already decoded" in capsys.readouterr().out
    assert (tmp_path / "layout.previous.json").is_file()
    assert main(["-C", str(tmp_path), "map", "status"]) == 0 and "decoded viewpoints: 4" in capsys.readouterr().out
    assert main(["-C", str(tmp_path), "map", "export", str(tmp_path / "coords.csv")]) == 0
    assert Layout.load(tmp_path / "coords.csv").n == 76


def test_map_commands_fail_helpfully_without_videos(tmp_path, capsys):
    main(["init", str(tmp_path), "--sim", "--leds", "20"])
    with pytest.raises(SystemExit, match="no videos found"):
        main(["-C", str(tmp_path), "map", "run"])
    assert main(["-C", str(tmp_path), "map", "solve"]) == 1
    assert "at least two viewpoints" in capsys.readouterr().err
    proj = Project.load(tmp_path)
    assert decode_project(proj) == [] and load_views(proj) == []
    with pytest.raises(SolveError):
        solve_project(proj)

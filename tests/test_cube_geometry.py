"""Tests for the keypoint convention. Run with: python -m pytest tests"""

from __future__ import annotations

import itertools
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cube_geometry import (  # noqa: E402
    CUBE_EDGES,
    CUBE_FACES,
    FLIP_IDX,
    canonical_order,
    canonicalize_keypoints,
    flip_keypoints_horizontal,
    signed_area,
    sticker_centres,
)

# Unit cube corners in the canonical topology: kp0-3 front (z = -1, towards camera)
# TL, TR, BR, BL with y down; kp(i+4) behind kp(i).
CUBE = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]


def rot(yaw: float, pitch: float, roll: float):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)

    def apply(p):
        x, y, z = p
        x, z = cy * x + sy * z, -sy * x + cy * z  # yaw about y
        y, z = cp * y - sp * z, sp * y + cp * z  # pitch about x
        x, y = cr * x - sr * y, sr * x + cr * y  # roll about z
        return x, y, z

    return apply


def project(yaw=0.0, pitch=0.0, roll=0.0, dist=6.0, f=500.0, c=(640.0, 480.0)):
    r = rot(yaw, pitch, roll)
    pts = []
    for p in CUBE:
        x, y, z = r(p)
        pts.append((c[0] + f * x / (z + dist), c[1] + f * y / (z + dist)))
    return pts


def flat(pts, v=2):
    out = []
    for x, y in pts:
        out += [x, y, v]
    return out


def test_faces_are_clockwise_when_facing_camera():
    pts = project()
    assert signed_area([pts[i] for i in CUBE_FACES[0]]) > 0
    assert signed_area([pts[i] for i in CUBE_FACES[1]]) < 0


def test_every_face_uses_cube_edges():
    edges = {frozenset(e) for e in CUBE_EDGES}
    for face in CUBE_FACES:
        for k in range(4):
            assert frozenset((face[k], face[(k + 1) % 4])) in edges


def test_frontal_view_is_already_canonical():
    assert canonical_order(project()) == list(range(8))


@pytest.mark.parametrize("yaw", [math.radians(a) for a in (-70, -50, 50, 70)])
def test_turned_cube_picks_the_bigger_face(yaw):
    pts = project(yaw=yaw)
    order = canonical_order(pts)
    front = [pts[i] for i in order[:4]]
    best = max(signed_area([pts[i] for i in f]) for f in CUBE_FACES)
    assert signed_area(front) == pytest.approx(best)
    assert set(order[:4]) != {0, 1, 2, 3}


def test_roll_beyond_45_degrees_moves_kp0():
    order = canonical_order(project(roll=math.radians(60)))
    assert set(order[:4]) == {0, 1, 2, 3}
    assert order[0] != 0


def test_canonical_labels_are_consistent():
    rng = random.Random(0)
    for _ in range(500):
        pts = project(yaw=rng.uniform(-1.4, 1.4), pitch=rng.uniform(-1.0, 1.0), roll=rng.uniform(-1.2, 1.2))
        order = canonical_order(pts)
        new = [pts[i] for i in order]
        front = new[:4]
        assert signed_area(front) > 0
        tops = [(front[k][1] + front[(k + 1) % 4][1]) / 2 for k in range(4)]
        assert tops[0] == min(tops)
        # back corners are joined to their front corner by a cube edge
        edges = {frozenset(e) for e in CUBE_EDGES}
        for i in range(4):
            assert frozenset((order[i], order[i + 4])) in edges


def test_canonicalize_is_idempotent_and_invariant_to_input_order():
    rng = random.Random(1)
    # The 48 symmetries of the cube act on labels; any relabelling of the same image
    # whose kp0-3 is a visible face (either direction) must give the same canonical label.
    perms = []
    for p in itertools.permutations(range(8)):
        if {frozenset((p[a], p[b])) for a, b in CUBE_EDGES} == {frozenset(e) for e in CUBE_EDGES}:
            perms.append(p)
    assert len(perms) == 48
    for _ in range(100):
        pts = project(yaw=rng.uniform(-1.4, 1.4), pitch=rng.uniform(-1.0, 1.0), roll=rng.uniform(-0.7, 0.7))
        visible = [set(f) for f in CUBE_FACES if signed_area([pts[i] for i in f]) > 0]
        usable = [p for p in perms if {p[0], p[1], p[2], p[3]} in visible]
        first = usable[0]
        ref, _ = canonicalize_keypoints(flat([pts[first[i]] for i in range(8)]))
        again, changed = canonicalize_keypoints(ref)
        assert again == ref and not changed
        for p in rng.sample(usable, 6):
            relabelled = [pts[p[i]] for i in range(8)]
            out, _ = canonicalize_keypoints(flat(relabelled))
            assert out == ref


def test_horizontal_flip_matches_flip_idx():
    rng = random.Random(2)
    for _ in range(300):
        pts = project(yaw=rng.uniform(-1.4, 1.4), pitch=rng.uniform(-1.0, 1.0), roll=rng.uniform(-1.2, 1.2))
        canon, _ = canonicalize_keypoints(flat(pts))
        flipped = flip_keypoints_horizontal(canon, 1280)
        recanon, changed = canonicalize_keypoints(flipped)
        assert not changed, "fliplr with FLIP_IDX must keep canonical labels canonical"
        assert recanon == flipped


def test_flip_idx_is_an_involution():
    assert [FLIP_IDX[i] for i in FLIP_IDX] == list(range(8))


def test_labels_with_unlabelled_corners_are_left_alone():
    kps = flat(project(yaw=1.0))
    kps[3 * 6 + 2] = 0
    out, changed = canonicalize_keypoints(kps)
    assert out == kps and not changed


def test_sticker_centres_of_a_square():
    centres = sticker_centres([(0, 0), (3, 0), (3, 3), (0, 3)])
    assert centres[0] == pytest.approx((0.5, 0.5))
    assert centres[4] == pytest.approx((1.5, 1.5))
    assert centres[8] == pytest.approx((2.5, 2.5))

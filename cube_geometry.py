"""Cube-corner geometry shared by the dataset converter and the evaluator.

Pure Python (no numpy, no torch) on purpose: this is the single definition of the
keypoint convention, and it has to be easy to port line-for-line to
rubik_training_cpp and to the Flutter app.

Keypoint convention (after :func:`canonicalize_keypoints`)
---------------------------------------------------------
* kp0-kp3 are the corners of the *front* face, in clockwise order in image space
  (x right, y down).
* The front face is the cube face with the largest projected area that faces the
  camera (positive signed area when its corners are walked outward-clockwise).
* kp0 is the left end of the face's *top edge*, where the top edge is the edge whose
  midpoint has the smallest y. kp1 is the right end of that edge, kp2 and kp3 follow
  clockwise.
* kp4-kp7 are the back corners: kp(i+4) is the corner joined to kp(i) by a cube edge
  that is not part of the front face.

Why "top edge" and not "top-left-most corner": the top-edge rule is exactly
mirror-equivariant. A horizontal flip keeps the same top edge and swaps its two
ends, so the flipped label is the original permuted by FLIP_IDX. That is what lets
training enable ``fliplr`` without teaching the model contradictory corner orders.
"""

from __future__ import annotations

from typing import Sequence

NUM_KEYPOINTS = 8

# Horizontal-flip permutation for the canonical convention (data.yaml ``flip_idx``).
FLIP_IDX = [1, 0, 3, 2, 5, 4, 7, 6]

# The 12 edges of the cube in keypoint indices (front ring, back ring, connectors).
CUBE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

# All 6 faces, each listed so that its corners run clockwise in the image when the
# face points at the camera (given kp0-3 clockwise and kp(i+4) behind kp(i)).
CUBE_FACES = [
    (0, 1, 2, 3),  # front
    (4, 7, 6, 5),  # back
    (0, 4, 5, 1),  # side through edge kp0-kp1
    (1, 5, 6, 2),  # side through edge kp1-kp2
    (2, 6, 7, 3),  # side through edge kp2-kp3
    (3, 7, 4, 0),  # side through edge kp3-kp0
]

Point = tuple[float, float]


def neighbours(corner: int) -> set[int]:
    return {b if a == corner else a for a, b in CUBE_EDGES if corner in (a, b)}


def signed_area(pts: Sequence[Point]) -> float:
    """Shoelace area. Positive when the points run clockwise in image space (y down)."""
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def canonical_order(pts: Sequence[Point]) -> list[int] | None:
    """Return the permutation ``order`` so that ``pts[order[k]]`` is canonical kp k.

    ``pts`` are the 8 corners in any order that respects the cube topology above
    (kp0-3 one face the labeller could see, in either direction, and kp(i+4) joined
    to kp(i)). Returns None when no face has a
    positive projected area (degenerate label), in which case callers should keep
    the label unchanged.
    """
    if len(pts) != NUM_KEYPOINTS:
        raise ValueError(f"expected {NUM_KEYPOINTS} points, got {len(pts)}")

    # The labeller's kp0-3 is a face they could see, so it must run clockwise. If it
    # runs counter-clockwise the whole label is mirrored (kp1 and kp3 swapped, and the
    # back to match); relabel it with the mirrored topology so the face windings in
    # CUBE_FACES hold.
    base = list(range(NUM_KEYPOINTS))
    if signed_area([pts[i] for i in range(4)]) < 0:
        base = [0, 3, 2, 1, 4, 7, 6, 5]

    best_face = None
    best_area = 0.0
    for face in CUBE_FACES:
        face = tuple(base[i] for i in face)
        area = signed_area([pts[i] for i in face])
        if area > best_area:
            best_area = area
            best_face = face
    if best_face is None:
        return None

    # Rotate so the face starts at the left end of its top edge. Because the face is
    # clockwise in the image, each edge (face[k], face[k+1]) runs left-to-right when it
    # is the top edge, so its start is the left end.
    def edge_mid_y(k: int) -> float:
        return (pts[best_face[k]][1] + pts[best_face[(k + 1) % 4]][1]) / 2.0

    start = min(range(4), key=lambda k: (edge_mid_y(k), k))
    front = [best_face[(start + k) % 4] for k in range(4)]

    face_set = set(front)
    back = []
    for c in front:
        (partner,) = neighbours(c) - face_set
        back.append(partner)
    return front + back


def canonicalize_keypoints(kps: Sequence[float]) -> tuple[list[float], bool]:
    """Reorder a flat COCO/YOLO keypoint list ``[x0, y0, v0, ..., x7, y7, v7]``.

    Returns ``(new_kps, changed)``. Labels with any v == 0 corner (unlabelled
    position) are returned unchanged, because their geometry can't be trusted.
    """
    if len(kps) < NUM_KEYPOINTS * 3:
        raise ValueError(f"expected {NUM_KEYPOINTS * 3} values, got {len(kps)}")
    triples = [tuple(kps[3 * i : 3 * i + 3]) for i in range(NUM_KEYPOINTS)]
    if any(int(t[2]) == 0 for t in triples):
        return list(kps[: NUM_KEYPOINTS * 3]), False
    order = canonical_order([(float(t[0]), float(t[1])) for t in triples])
    if order is None:
        return list(kps[: NUM_KEYPOINTS * 3]), False
    out: list[float] = []
    for i in order:
        out.extend(triples[i])
    return out, order != list(range(NUM_KEYPOINTS))


def flip_keypoints_horizontal(kps: Sequence[float], width: float) -> list[float]:
    """Mirror a flat keypoint list the way Ultralytics' ``fliplr`` does with FLIP_IDX."""
    triples = [kps[3 * i : 3 * i + 3] for i in range(NUM_KEYPOINTS)]
    mirrored = [(width - t[0], t[1], t[2]) for t in triples]
    out: list[float] = []
    for i in FLIP_IDX:
        out.extend(mirrored[i])
    return out


def bilinear(quad: Sequence[Point], u: float, v: float) -> Point:
    """Point at (u, v) in [0, 1]^2 of a quad given as (TL, TR, BR, BL)."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    top = (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)
    bottom = (x3 + (x2 - x3) * u, y3 + (y2 - y3) * u)
    return (top[0] + (bottom[0] - top[0]) * v, top[1] + (bottom[1] - top[1]) * v)


def sticker_centres(quad: Sequence[Point], n: int = 3) -> list[Point]:
    """Centres of the n x n stickers of a face quad (TL, TR, BR, BL), row-major.

    Matches how the app samples sticker colours from the predicted front face.
    """
    steps = [(i + 0.5) / n for i in range(n)]
    return [bilinear(quad, u, v) for v in steps for u in steps]


def mean_edge_length(quad: Sequence[Point]) -> float:
    total = 0.0
    for i in range(4):
        (ax, ay), (bx, by) = quad[i], quad[(i + 1) % 4]
        total += ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    return total / 4.0

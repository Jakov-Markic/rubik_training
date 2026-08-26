from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Automated sanity check for CVAT keypoint label ordering. A cube face's 4 "
            "corners, labeled in the correct rotational order (e.g. TL,TR,BR,BL), can "
            "never project to a self-intersecting (bowtie) quad under any camera angle - "
            "that's a projective-geometry fact, not a heuristic. If a labeled quad IS "
            "self-intersecting, two of its corner labels were swapped for that image, "
            "which is exactly the kind of inconsistency that confuses a keypoint model "
            "(it gets contradictory signal about what 'corner 0' physically means)."
        )
    )
    parser.add_argument(
        "--source",
        action="append",
        nargs=2,
        metavar=("JSON", "IMAGES_ROOT"),
        required=True,
        help="Pair of (coco_json, images_root). Repeatable.",
    )
    parser.add_argument("--keypoint-label", default="cube_corners")
    return parser.parse_args()


def segments_intersect(p1, p2, p3, p4) -> bool:
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    return False


def quad_self_intersects(pts: list[tuple[float, float]]) -> bool:
    # pts = [p0, p1, p2, p3] in intended traversal order (edges 0-1,1-2,2-3,3-0).
    # A simple (non-self-intersecting) quad's only possible crossing is between
    # the two non-adjacent edge pairs: (0-1 vs 2-3) and (1-2 vs 3-0).
    p0, p1, p2, p3 = pts
    return segments_intersect(p0, p1, p2, p3) or segments_intersect(p1, p2, p3, p0)


def signed_area(pts: list[tuple[float, float]]) -> float:
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def main() -> None:
    args = parse_args()

    total = 0
    front_bad = 0
    back_bad = 0
    front_cw = 0
    front_ccw = 0
    bad_files: list[str] = []

    for json_str, images_root_str in args.source:
        coco = json.loads(Path(json_str).read_text(encoding="utf-8"))
        cat_by_id = {int(c["id"]): str(c.get("name", "")) for c in coco.get("categories", [])}
        images_by_id = {int(im["id"]): im for im in coco.get("images", [])}

        for ann in coco.get("annotations", []):
            if cat_by_id.get(int(ann.get("category_id", -1))) != args.keypoint_label:
                continue
            if "keypoints" not in ann:
                continue
            kp = ann["keypoints"]
            pts = [(kp[3 * i], kp[3 * i + 1]) for i in range(8)]
            vis = [int(kp[3 * i + 2]) for i in range(8)]
            image = images_by_id.get(int(ann["image_id"]))
            fname = str(image["file_name"]) if image else f"image_id={ann['image_id']}"
            total += 1

            front = pts[0:4]
            back = pts[4:8]
            front_vis = all(v > 0 for v in vis[0:4])
            back_vis = all(v > 0 for v in vis[4:8])

            is_bad = False
            if front_vis:
                if quad_self_intersects(front):
                    front_bad += 1
                    is_bad = True
                else:
                    area = signed_area(front)
                    if area > 0:
                        front_ccw += 1
                    else:
                        front_cw += 1
            if back_vis and quad_self_intersects(back):
                back_bad += 1
                is_bad = True

            if is_bad:
                bad_files.append(fname)

    print(f"Checked {total} labeled cubes.")
    print(f"Front-face self-intersecting (BAD - corner order wrong): {front_bad}")
    print(f"Back-face self-intersecting (BAD - corner order wrong): {back_bad}")
    print(f"Front-face winding direction: {front_cw} clockwise, {front_ccw} counter-clockwise "
          f"(a real mix is normal - depends on which side of the cube faces the camera)")
    if bad_files:
        print("\nFiles with a self-intersecting quad (check/relabel these in CVAT):")
        for f in bad_files:
            print(f"  {f}")
    else:
        print("\nNo self-intersecting quads found - corner ordering looks structurally consistent.")


if __name__ == "__main__":
    main()

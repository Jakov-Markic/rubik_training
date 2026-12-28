from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from cube_geometry import FLIP_IDX, canonicalize_keypoints

# Ultralytics rejects a whole label file (and silently drops the image) when any
# normalised coordinate is outside [-0.01, 1.01]. See ultralytics/data/utils.py
# verify_image_label.
COORD_TOLERANCE = 0.01

# extract_video_frames.py names frames "<clip>_<frame index>.jpg".
FRAME_NAME_RE = re.compile(r"^(?P<prefix>.+?)_(?P<index>\d+)$")
# Phone photos are named "YYYYMMDD_HHMMSS".
TIMESTAMP_NAME_RE = re.compile(r"^(?P<stamp>\d{8}_\d{6})")

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a COCO keypoints dataset to YOLO pose format. Canonicalises the "
            "corner order (see cube_geometry.py) and splits train/val by clip or photo "
            "session instead of by single frame, so near-identical neighbouring frames "
            "can't land on both sides."
        )
    )
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--keypoint-label", type=str, default="cube_corners")
    parser.add_argument("--num-keypoints", type=int, default=8)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-canonicalize",
        action="store_true",
        help="Keep the corner order exactly as labelled (disables fliplr in data.yaml).",
    )
    parser.add_argument(
        "--split-mode",
        choices=["group", "frame"],
        default="group",
        help=(
            "'group' (default): whole clips/sessions go to one split. 'frame': the old "
            "per-image random split, kept only to reproduce v7-era numbers."
        ),
    )
    parser.add_argument(
        "--group-window",
        action="append",
        default=[],
        metavar="TAG=N",
        help=(
            "For '<prefix>_<number>' names under dataset tag TAG, cut each prefix into "
            "blocks of N consecutive numbers instead of keeping the whole prefix as one "
            "group. Use it for numbered photo sets that are not video clips, e.g. "
            "real_cube=10. Repeatable."
        ),
    )
    parser.add_argument(
        "--session-gap-s",
        type=float,
        default=10.0,
        help="Timestamp-named photos further apart than this start a new session group.",
    )
    parser.add_argument(
        "--test-group",
        action="append",
        default=[],
        metavar="REGEX",
        help=(
            "Groups whose id matches this regex go to a held-out 'test' split that is "
            "never trained on or used for checkpoint selection. Repeatable. Group ids "
            "look like 'extra1/vid3' or 'real_life/20260809_144516'."
        ),
    )
    parser.add_argument(
        "--split-from",
        type=Path,
        default=None,
        help="Reuse the image->split assignment from an earlier split.json (e.g. for the C++ trainer).",
    )
    return parser.parse_args()


# --------------------------------------------------------------------------- groups


def _parse_windows(values: list[str]) -> dict[str, int]:
    windows: dict[str, int] = {}
    for item in values:
        tag, _, n = item.partition("=")
        if not tag or not n.isdigit() or int(n) <= 0:
            raise ValueError(f"--group-window expects TAG=N with N > 0, got {item!r}")
        windows[tag] = int(n)
    return windows


def _split_tag(file_name: str) -> tuple[str, str]:
    """merge_coco_keypoints_datasets.py names files '<tag>__<original name>'."""
    stem = Path(file_name).stem
    if "__" in stem:
        tag, rest = stem.split("__", 1)
        return tag, rest
    return "", stem


def assign_groups(file_names: list[str], windows: dict[str, int], session_gap_s: float) -> dict[str, str]:
    """Map every file name to a group id. Images in one group are near-duplicates risk."""
    groups: dict[str, str] = {}
    stamps_by_tag: dict[str, list[tuple[datetime, str]]] = defaultdict(list)

    for name in file_names:
        tag, stem = _split_tag(name)
        ts = TIMESTAMP_NAME_RE.match(stem)
        if ts:
            try:
                stamps_by_tag[tag].append((datetime.strptime(ts["stamp"], "%Y%m%d_%H%M%S"), name))
                continue
            except ValueError:
                pass
        fm = FRAME_NAME_RE.match(stem)
        if fm:
            window = windows.get(tag)
            gid = f"{tag}/{fm['prefix']}"
            if window:
                gid += f"#{int(fm['index']) // window}"
            groups[name] = gid
        else:
            groups[name] = f"{tag}/{stem}"

    for tag, items in stamps_by_tag.items():
        items.sort()
        session_start = None
        previous = None
        for when, name in items:
            if previous is None or (when - previous).total_seconds() > session_gap_s:
                session_start = when
            previous = when
            groups[name] = f"{tag}/{session_start:%Y%m%d_%H%M%S}"
    return groups


def split_by_group(
    names: list[str], groups: dict[str, str], train_ratio: float, seed: int, test_patterns: list[str]
) -> dict[str, str]:
    """Assign whole groups to train/val (stratified per dataset tag) and test (by regex)."""
    test_res = [re.compile(p) for p in test_patterns]
    split: dict[str, str] = {}

    members: dict[str, list[str]] = defaultdict(list)
    for name in names:
        members[groups[name]].append(name)

    by_tag: dict[str, list[str]] = defaultdict(list)
    for gid in sorted(members):
        if any(r.search(gid) for r in test_res):
            for name in members[gid]:
                split[name] = "test"
            continue
        by_tag[gid.split("/", 1)[0]].append(gid)

    rng = random.Random(seed)
    for tag in sorted(by_tag):
        gids = by_tag[tag]
        rng.shuffle(gids)
        total = sum(len(members[g]) for g in gids)
        target = total * (1.0 - train_ratio)
        val_count = 0
        for gid in gids:
            size = len(members[gid])
            # Take a group if it brings val closer to its target without leaving a
            # tag with no training data.
            takes = val_count < target and abs(val_count + size - target) <= abs(val_count - target)
            takes = takes and (total - val_count - size) > 0
            for name in members[gid]:
                split[name] = "val" if takes else "train"
            if takes:
                val_count += size
    return split


def split_by_frame(names: list[str], train_ratio: float, seed: int) -> dict[str, str]:
    shuffled = list(names)
    random.seed(seed)
    random.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * train_ratio))
    return {n: ("train" if i < cut else "val") for i, n in enumerate(shuffled)}


# --------------------------------------------------------------------------- labels


def _bbox_from_keypoints(keypoints: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    visible = []
    for i in range(0, len(keypoints), 3):
        x, y, v = keypoints[i], keypoints[i + 1], int(keypoints[i + 2])
        if v > 0:
            visible.append((x, y))
    if not visible:
        return 0.5, 0.5, 0.2, 0.2

    min_x = max(0.0, min(x for x, _ in visible))
    max_x = min(float(width), max(x for x, _ in visible))
    min_y = max(0.0, min(y for _, y in visible))
    max_y = min(float(height), max(y for _, y in visible))

    cx = ((min_x + max_x) / 2.0) / width
    cy = ((min_y + max_y) / 2.0) / height
    bw = max(1.0, max_x - min_x) / width
    bh = max(1.0, max_y - min_y) / height
    return cx, cy, bw, bh


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def build_label_line(ann: dict, w: int, h: int, num_keypoints: int, stats: Counter) -> str | None:
    keypoints = ann["keypoints"]
    if len(keypoints) < num_keypoints * 3:
        stats["skipped_short_keypoints"] += 1
        return None

    if "bbox" in ann and len(ann["bbox"]) >= 4 and float(ann["bbox"][2]) > 0 and float(ann["bbox"][3]) > 0:
        x, y, bw, bh = [float(v) for v in ann["bbox"][:4]]
        # Clip the box to the image, as Ultralytics would otherwise drop the image.
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
        cx = (x0 + x1) / 2.0 / w
        cy = (y0 + y1) / 2.0 / h
        bw_n = max(1e-6, (x1 - x0) / w)
        bh_n = max(1e-6, (y1 - y0) / h)
    else:
        cx, cy, bw_n, bh_n = _bbox_from_keypoints(keypoints, w, h)

    parts = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw_n:.6f}", f"{bh_n:.6f}"]
    for i in range(num_keypoints):
        x = float(keypoints[3 * i]) / w
        y = float(keypoints[3 * i + 1]) / h
        v = int(keypoints[3 * i + 2])
        if v > 0 and not (-COORD_TOLERANCE <= x <= 1 + COORD_TOLERANCE and -COORD_TOLERANCE <= y <= 1 + COORD_TOLERANCE):
            # Corner guessed outside the frame. Mark it unlabelled, which is what
            # Ultralytics does itself when augmentation pushes a corner out of frame.
            stats["keypoints_outside_image"] += 1
            x, y, v = 0.0, 0.0, 0
        elif v > 0:
            x, y = _clip01(x), _clip01(y)
        else:
            x, y = 0.0, 0.0
        parts.extend([f"{x:.6f}", f"{y:.6f}", str(v)])
    return " ".join(parts)


# --------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    canonicalize = not args.no_canonicalize and args.num_keypoints == 8

    coco = json.loads(args.coco_json.read_text(encoding="utf-8"))
    categories = coco.get("categories", [])
    images = {int(im["id"]): im for im in coco.get("images", [])}
    annotations = coco.get("annotations", [])

    keypoint_cat_id = None
    for cat in categories:
        if str(cat.get("name")) == args.keypoint_label:
            keypoint_cat_id = int(cat["id"])
            break
    if keypoint_cat_id is None:
        raise ValueError(f"Category '{args.keypoint_label}' not found in COCO categories")

    # Group annotations per image: one label file per image must hold every cube in
    # it (writing one file per annotation used to overwrite earlier cubes).
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in annotations:
        if int(ann.get("category_id", -1)) != keypoint_cat_id or "keypoints" not in ann:
            continue
        if int(ann["image_id"]) in images:
            anns_by_image[int(ann["image_id"])].append(ann)

    stats: Counter = Counter()
    if canonicalize:
        for anns in anns_by_image.values():
            for ann in anns:
                if len(ann["keypoints"]) < args.num_keypoints * 3:
                    continue  # counted as skipped_short_keypoints when the label is written
                new_kps, changed = canonicalize_keypoints(ann["keypoints"])
                ann["keypoints"] = new_kps
                stats["canonical_reordered" if changed else "canonical_unchanged"] += 1

    names = sorted(str(images[i]["file_name"]) for i in anns_by_image)
    groups = assign_groups(names, _parse_windows(args.group_window), args.session_gap_s)
    if args.split_from is not None:
        previous = json.loads(args.split_from.read_text(encoding="utf-8"))["images"]
        missing = [n for n in names if n not in previous]
        if missing:
            raise ValueError(f"{len(missing)} images are not in {args.split_from}, e.g. {missing[:3]}")
        split = {n: previous[n]["split"] for n in names}
    elif args.split_mode == "frame":
        split = split_by_frame(names, args.train_ratio, args.seed)
    else:
        split = split_by_group(names, groups, args.train_ratio, args.seed, args.test_group)

    for name in SPLITS:
        # Clear first: earlier runs' images/labels never get removed otherwise, so a
        # dataset that has been regenerated multiple times (e.g. after dropping a source)
        # silently accumulates every prior run's files underneath the current ones, and
        # training (which scans these directories directly, not a manifest) picks up all
        # of it. See rubik_training_cpp/README_CPP.md for how this was found.
        shutil.rmtree(args.output_root / "images" / name, ignore_errors=True)
        shutil.rmtree(args.output_root / "labels" / name, ignore_errors=True)

    written: Counter = Counter()
    for image_id, anns in sorted(anns_by_image.items()):
        image = images[image_id]
        img_name = str(image["file_name"])
        src_img = args.images_root / img_name
        if not src_img.exists():
            stats["skipped_missing_image"] += 1
            continue
        w = int(image.get("width", 1))
        h = int(image.get("height", 1))
        lines = [ln for ann in anns if (ln := build_label_line(ann, w, h, args.num_keypoints, stats))]
        if not lines:
            continue

        split_name = split[img_name]
        (args.output_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (args.output_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, args.output_root / "images" / split_name / img_name)
        label_path = args.output_root / "labels" / split_name / f"{Path(img_name).stem}.txt"
        label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written[split_name] += 1
        if len(lines) > 1:
            stats["images_with_multiple_cubes"] += 1

    for name in ("train", "val"):
        # Ultralytics needs both folders to exist even if one is empty.
        (args.output_root / "images" / name).mkdir(parents=True, exist_ok=True)
        (args.output_root / "labels" / name).mkdir(parents=True, exist_ok=True)

    yaml_lines = [
        f"path: {args.output_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if written["test"]:
        yaml_lines.append("test: images/test")
    yaml_lines += ["nc: 1", "names:", "  0: cube", f"kpt_shape: [{args.num_keypoints}, 3]"]
    if canonicalize:
        # Only valid for canonical labels: see cube_geometry.py.
        yaml_lines.append(f"flip_idx: {FLIP_IDX}")
    (args.output_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest = {
        "source": str(args.coco_json),
        "split_mode": "from:" + str(args.split_from) if args.split_from else args.split_mode,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "canonical_keypoints": canonicalize,
        "images": {n: {"split": split[n], "group": groups[n]} for n in names},
    }
    (args.output_root / "split.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    group_split: dict[str, set[str]] = defaultdict(set)
    for n in names:
        group_split[groups[n]].add(split[n])
    leaking = sorted(g for g, s in group_split.items() if len(s) > 1)

    print(f"Wrote YOLO pose dataset to {args.output_root}")
    for name in SPLITS:
        if written[name] or name != "test":
            n_groups = sum(1 for s in group_split.values() if s == {name})
            print(f"{name} images: {written[name]} ({n_groups} groups)")
    for key in sorted(stats):
        print(f"{key}: {stats[key]}")
    if leaking:
        print(f"WARNING: {len(leaking)} groups are split across train/val/test: {leaking[:5]}")
    if written["val"] == 0:
        print("WARNING: validation split is empty; lower --train-ratio or add more groups.")


if __name__ == "__main__":
    main()

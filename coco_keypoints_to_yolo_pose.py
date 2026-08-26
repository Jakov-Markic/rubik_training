from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert COCO keypoints dataset to YOLO pose format.")
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--keypoint-label", type=str, default="cube_corners")
    parser.add_argument("--num-keypoints", type=int, default=8)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _bbox_from_keypoints(keypoints: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    visible = []
    for i in range(0, len(keypoints), 3):
        x, y, v = keypoints[i], keypoints[i + 1], int(keypoints[i + 2])
        if v > 0:
            visible.append((x, y))
    if not visible:
        return 0.5, 0.5, 0.2, 0.2

    min_x = min(x for x, _ in visible)
    max_x = max(x for x, _ in visible)
    min_y = min(y for _, y in visible)
    max_y = max(y for _, y in visible)

    cx = ((min_x + max_x) / 2.0) / width
    cy = ((min_y + max_y) / 2.0) / height
    bw = max(1.0, max_x - min_x) / width
    bh = max(1.0, max_y - min_y) / height
    return cx, cy, bw, bh


def main() -> None:
    args = parse_args()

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

    samples: list[tuple[dict, dict]] = []
    for ann in annotations:
        if int(ann.get("category_id", -1)) != keypoint_cat_id:
            continue
        image = images.get(int(ann["image_id"]))
        if image is None:
            continue
        if "keypoints" not in ann:
            continue
        samples.append((image, ann))

    random.seed(args.seed)
    random.shuffle(samples)

    split_idx = max(1, int(len(samples) * args.train_ratio))
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]

    for split in ["train", "val"]:
        # Clear first: earlier runs' images/labels never get removed otherwise, so a
        # dataset that has been regenerated multiple times (e.g. after dropping a source)
        # silently accumulates every prior run's files underneath the current ones, and
        # training (which scans these directories directly, not a manifest) picks up all
        # of it. See rubik_training_cpp/README_CPP.md for how this was found.
        shutil.rmtree(args.output_root / "images" / split, ignore_errors=True)
        shutil.rmtree(args.output_root / "labels" / split, ignore_errors=True)
        (args.output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    def write_split(split_name: str, split_samples: list[tuple[dict, dict]]) -> int:
        written = 0
        for image, ann in split_samples:
            img_name = str(image["file_name"])
            src_img = args.images_root / img_name
            if not src_img.exists():
                continue

            dst_img = args.output_root / "images" / split_name / img_name
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)

            w = int(image.get("width", 1))
            h = int(image.get("height", 1))

            if "bbox" in ann and len(ann["bbox"]) >= 4:
                x, y, bw, bh = [float(v) for v in ann["bbox"][:4]]
                cx = (x + bw / 2.0) / w
                cy = (y + bh / 2.0) / h
                bw_n = max(1e-6, bw / w)
                bh_n = max(1e-6, bh / h)
            else:
                cx, cy, bw_n, bh_n = _bbox_from_keypoints(ann["keypoints"], w, h)

            keypoints = ann["keypoints"]
            if len(keypoints) < args.num_keypoints * 3:
                continue

            parts = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw_n:.6f}", f"{bh_n:.6f}"]
            for i in range(args.num_keypoints):
                x = float(keypoints[3 * i]) / w
                y = float(keypoints[3 * i + 1]) / h
                v = int(keypoints[3 * i + 2])
                parts.extend([f"{x:.6f}", f"{y:.6f}", str(v)])

            label_path = args.output_root / "labels" / split_name / f"{Path(img_name).stem}.txt"
            label_path.write_text(" ".join(parts) + "\n", encoding="utf-8")
            written += 1
        return written

    train_written = write_split("train", train_samples)
    val_written = write_split("val", val_samples)

    data_yaml = args.output_root / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {args.output_root.resolve()}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names:",
                "  0: cube",
                f"kpt_shape: [{args.num_keypoints}, 3]",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Wrote YOLO pose dataset to {args.output_root}")
    print(f"train samples: {train_written}")
    print(f"val samples: {val_written}")


if __name__ == "__main__":
    main()

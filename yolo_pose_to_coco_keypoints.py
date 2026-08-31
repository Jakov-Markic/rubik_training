from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO pose txt labels to a CVAT-importable COCO keypoints JSON."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Directory with images (e.g. pseudo_labels/images/train)",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        required=True,
        help="Directory with YOLO pose labels (e.g. pseudo_labels/labels/train)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Destination COCO keypoints JSON file",
    )
    parser.add_argument(
        "--num-keypoints",
        type=int,
        default=8,
        help="Number of keypoints per object",
    )
    parser.add_argument(
        "--category-name",
        type=str,
        default="cube_corners",
        help=(
            "Category name to write into COCO categories. Must match the "
            "skeleton label's name in the CVAT task ('cube_corners' by "
            "convention - see real_keypoints/keypoints2/video_coco's own "
            "COCO exports), not the plain 'cube' bbox label, or CVAT's "
            "import will fail with 'Label kp0 is not registered'."
        ),
    )
    return parser.parse_args()


def _read_image_size(image_path: Path) -> tuple[int, int]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    h, w = img.shape[:2]
    return w, h


def _parse_yolo_pose_line(line: str, num_keypoints: int) -> tuple[float, float, float, float, list[float]]:
    parts = line.strip().split()
    expected = 5 + num_keypoints * 3
    if len(parts) < expected:
        raise ValueError(f"Label line is too short: expected at least {expected} values, got {len(parts)}")

    vals = [float(v) for v in parts]
    cx, cy, bw, bh = vals[1], vals[2], vals[3], vals[4]
    kpts = vals[5 : 5 + num_keypoints * 3]
    return cx, cy, bw, bh, kpts


def main() -> None:
    args = parse_args()
    images_dir = args.images_dir.resolve()
    labels_dir = args.labels_dir.resolve()
    output_json = args.output_json.resolve()

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    image_files = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    images = []
    annotations = []

    image_id = 1
    ann_id = 1

    for image_path in image_files:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue

        width, height = _read_image_size(image_path)
        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )

        # Keep only the first object line per image for this cube-corner task.
        line = label_path.read_text(encoding="utf-8").splitlines()[0].strip()
        if not line:
            image_id += 1
            continue

        cx, cy, bw, bh, kpts_norm = _parse_yolo_pose_line(line, args.num_keypoints)

        abs_bw = bw * width
        abs_bh = bh * height
        abs_x = (cx * width) - abs_bw / 2.0
        abs_y = (cy * height) - abs_bh / 2.0

        coco_kpts: list[float] = []
        visible_count = 0
        for i in range(args.num_keypoints):
            x_n = kpts_norm[3 * i]
            y_n = kpts_norm[3 * i + 1]
            v = int(kpts_norm[3 * i + 2])

            x = x_n * width
            y = y_n * height
            coco_kpts.extend([x, y, v])
            if v > 0:
                visible_count += 1

        annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [abs_x, abs_y, abs_bw, abs_bh],
                "area": abs_bw * abs_bh,
                "iscrowd": 0,
                "num_keypoints": visible_count,
                "keypoints": coco_kpts,
            }
        )

        image_id += 1
        ann_id += 1

    categories = [
        {
            "id": 1,
            "name": args.category_name,
            "supercategory": "object",
            "keypoints": [f"kp{i}" for i in range(args.num_keypoints)],
            "skeleton": [],
        }
    ]

    coco = {
        "info": {
            "description": "Pseudo labels converted from YOLO pose to COCO keypoints for CVAT review",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote COCO keypoints JSON: {output_json}")
    print(f"Images: {len(images)}")
    print(f"Annotations: {len(annotations)}")


if __name__ == "__main__":
    main()

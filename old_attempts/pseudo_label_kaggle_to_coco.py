from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pseudo-label Kaggle Rubik images into COCO keypoints format.")
    parser.add_argument("--model", type=Path, required=True, help="Trained YOLO pose checkpoint")
    parser.add_argument("--images-root", type=Path, required=True, help="Folder with Kaggle images (searched recursively)")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-images", type=Path, required=True, help="Folder where accepted images are copied")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--kp-conf", type=float, default=0.25)
    parser.add_argument("--num-keypoints", type=int, default=8)
    return parser.parse_args()


def _iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            yield p


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.model.resolve()))

    args.output_images.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []

    image_id = 1
    ann_id = 1

    for image_path in sorted(_iter_images(args.images_root.resolve())):
        results = model.predict(source=str(image_path), imgsz=args.imgsz, conf=args.conf, verbose=False, stream=False)
        if not results:
            continue

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        if r.keypoints is None or r.keypoints.xy is None or len(r.keypoints.xy) == 0:
            continue

        conf_tensor = r.boxes.conf.detach().cpu().numpy().astype(np.float32)
        best_idx = int(np.argmax(conf_tensor))

        box = r.boxes[best_idx].xyxy.detach().cpu().numpy().reshape(-1)
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)

        key_xy = r.keypoints.xy[best_idx].detach().cpu().numpy().astype(np.float32)
        key_cf = r.keypoints.conf[best_idx].detach().cpu().numpy().astype(np.float32)

        kpts = []
        vis = 0
        for i in range(min(args.num_keypoints, len(key_xy))):
            x, y = float(key_xy[i, 0]), float(key_xy[i, 1])
            v = 2 if float(key_cf[i]) >= args.kp_conf else 0
            if v > 0:
                vis += 1
            kpts.extend([x, y, v])

        while len(kpts) < args.num_keypoints * 3:
            kpts.extend([0.0, 0.0, 0])

        if vis < 4:
            continue

        out_name = image_path.name
        dst = args.output_images / out_name
        if not dst.exists():
            dst.write_bytes(image_path.read_bytes())

        h, w = map(int, r.orig_shape[:2])
        images.append({"id": image_id, "file_name": out_name, "width": w, "height": h, "license": 0})
        annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": 2,
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
                "num_keypoints": vis,
                "keypoints": kpts,
            }
        )

        image_id += 1
        ann_id += 1

    coco = {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {"description": "Kaggle pseudo-labeled COCO keypoints", "version": "1.0"},
        "categories": [
            {"id": 1, "name": "cube", "supercategory": "object", "keypoints": [], "skeleton": []},
            {
                "id": 2,
                "name": "cube_corners",
                "supercategory": "object",
                "keypoints": ["kp0", "kp1", "kp2", "kp3", "kp4", "kp5", "kp6", "kp7"],
                "skeleton": [[1, 2], [2, 3], [3, 4], [4, 1], [5, 6], [6, 7], [7, 8], [8, 5], [1, 5], [2, 6], [3, 7], [4, 8]],
            },
        ],
        "images": images,
        "annotations": annotations,
    }

    args.output_json.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    print(f"images={len(images)} annotations={len(annotations)}")


if __name__ == "__main__":
    main()

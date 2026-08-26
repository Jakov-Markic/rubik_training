from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare pose-model predictions against manual COCO keypoints and write overlays + CSV metrics."
    )
    parser.add_argument("--model", type=Path, required=True, help="Trained YOLO pose checkpoint")
    parser.add_argument("--coco-json", type=Path, required=True, help="Manual COCO keypoints JSON")
    parser.add_argument("--images-root", type=Path, required=True, help="Image root for the COCO JSON")
    parser.add_argument("--output-root", type=Path, default=Path("comparison_outputs"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images")
    return parser.parse_args()


def _resolve_existing_path(path_arg: Path) -> Path:
    candidate = Path(path_arg)
    attempts: list[Path] = []

    if candidate.is_absolute():
        attempts.append(candidate)
    else:
        attempts.append((Path.cwd() / candidate).resolve())
        attempts.append((ROOT / candidate).resolve())
        attempts.append((ROOT / "runs" / "pose" / candidate).resolve())

        parts = candidate.parts
        if len(parts) >= 2 and parts[0] == "runs" and parts[1] == "pose":
            tail = Path(*parts[2:])
            attempts.append((ROOT / "runs" / "pose" / "runs" / "pose" / tail).resolve())

    for attempt in attempts:
        if attempt.exists():
            return attempt

    tried = "\n".join(f"  - {p}" for p in attempts)
    raise FileNotFoundError(f"Model checkpoint not found. Tried:\n{tried}")


def _draw_points(image: np.ndarray, keypoints: list[tuple[float, float, int]], color: tuple[int, int, int], prefix: str) -> None:
    for idx, (x, y, v) in enumerate(keypoints):
        if v <= 0:
            continue
        center = (int(round(x)), int(round(y)))
        cv2.circle(image, center, 10, color, 2)
        cv2.putText(image, f"{prefix}{idx}", (center[0] + 8, center[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def _parse_gt(ann: dict) -> list[tuple[float, float, int]]:
    values = ann["keypoints"]
    out = []
    for i in range(0, len(values), 3):
        out.append((float(values[i]), float(values[i + 1]), int(values[i + 2])))
    return out


def main() -> None:
    args = parse_args()
    model_path = _resolve_existing_path(args.model)
    model = YOLO(str(model_path))
    coco = json.loads(args.coco_json.read_text(encoding="utf-8"))

    cat_id = None
    for cat in coco.get("categories", []):
        if cat.get("name") == "cube_corners":
            cat_id = int(cat["id"])
            break
    if cat_id is None:
        raise ValueError("Category 'cube_corners' not found in COCO JSON")

    images = {int(img["id"]): img for img in coco.get("images", [])}
    annotations = [ann for ann in coco.get("annotations", []) if int(ann.get("category_id", -1)) == cat_id]
    annotations.sort(key=lambda ann: int(ann["image_id"]))

    if args.max_images > 0:
        annotations = annotations[: args.max_images]

    args.output_root.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.output_root / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_root / "metrics.csv"

    rows: list[dict[str, str | float | int]] = []

    for ann in annotations:
        image_info = images[int(ann["image_id"])]
        image_path = args.images_root / str(image_info["file_name"])
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        result = model.predict(source=str(image_path), imgsz=args.imgsz, conf=args.conf, verbose=False, stream=False)[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None or result.keypoints.xy is None:
            continue

        confs = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
        best_idx = int(np.argmax(confs))
        pred_xy = result.keypoints.xy[best_idx].detach().cpu().numpy().astype(np.float32)
        pred_cf = result.keypoints.conf[best_idx].detach().cpu().numpy().astype(np.float32)

        gt = _parse_gt(ann)
        pred: list[tuple[float, float, int]] = []
        for idx in range(min(len(gt), len(pred_xy))):
            pred.append((float(pred_xy[idx, 0]), float(pred_xy[idx, 1]), 2 if float(pred_cf[idx]) >= 0.25 else 0))

        errors = []
        visible_count = 0
        for (gx, gy, gv), (px, py, pv) in zip(gt, pred):
            if gv > 0:
                visible_count += 1
                if pv > 0:
                    errors.append(float(np.hypot(px - gx, py - gy)))

        mean_error = float(np.mean(errors)) if errors else -1.0
        matched = len(errors)

        vis = image.copy()
        _draw_points(vis, gt, (0, 255, 0), "gt")
        _draw_points(vis, pred, (0, 0, 255), "pr")
        cv2.putText(
            vis,
            f"mean_px_error={mean_error:.1f} matched={matched}/{visible_count}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
        cv2.imwrite(str(overlay_dir / image_info["file_name"]), vis)

        rows.append(
            {
                "file_name": str(image_info["file_name"]),
                "visible_gt": visible_count,
                "matched_pred": matched,
                "mean_px_error": round(mean_error, 3),
            }
        )

    rows.sort(key=lambda row: float(row["mean_px_error"]), reverse=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "visible_gt", "matched_pred", "mean_px_error"])
        writer.writeheader()
        writer.writerows(rows)

    valid_errors = [float(row["mean_px_error"]) for row in rows if float(row["mean_px_error"]) >= 0]
    print(f"Compared images: {len(rows)}")
    if valid_errors:
        print(f"Mean pixel error: {float(np.mean(valid_errors)):.2f}")
        print(f"Median pixel error: {float(np.median(valid_errors)):.2f}")
    print(f"Model: {model_path}")
    print(f"Metrics CSV: {csv_path}")
    print(f"Overlay dir: {overlay_dir}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

# Same order/skeleton convention as detector_service.dart's _cubeObjectPoints:
# 0-3 front face (TL,TR,BR,BL), 4-7 back face (TL,TR,BR,BL).
SKELETON = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
KP_COLORS_BGR = [
    (0, 0, 255), (0, 128, 255), (0, 255, 255), (0, 255, 0),
    (255, 255, 0), (255, 128, 0), (255, 0, 0), (255, 0, 255),
]


def _resolve_image(images_root: Path, file_name: str) -> Path | None:
    direct = images_root / file_name
    if direct.exists():
        return direct
    basename = Path(file_name).name
    flat = images_root / basename
    if flat.exists():
        return flat
    matches = list(images_root.rglob(basename))
    if len(matches) == 1:
        return matches[0]
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render numbered keypoints + skeleton over labeled images, as a contact-sheet grid, for a quick visual QA of label ordering consistency."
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
    parser.add_argument("--output", type=Path, default=ROOT / "label_qa" / "contact_sheet.jpg")
    parser.add_argument("--thumb-size", type=int, default=260)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--skip", type=int, default=0, help="Skip the first N matched annotations (for paging through in batches).")
    parser.add_argument(
        "--crop-to-cube",
        action="store_true",
        help="Crop tightly around each labeled cube instead of showing the full photo (much more legible at small thumb sizes).",
    )
    return parser.parse_args()


def render_one(
    img_path: Path, keypoints: list[float], thumb_size: int, crop_to_cube: bool = False
) -> np.ndarray | None:
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    pts = []
    vis = []
    for i in range(8):
        x, y, v = keypoints[3 * i], keypoints[3 * i + 1], int(keypoints[3 * i + 2])
        pts.append((x, y))
        vis.append(v)

    if crop_to_cube:
        visible_pts = [p for p, v in zip(pts, vis) if v > 0]
        if visible_pts:
            xs = [p[0] for p in visible_pts]
            ys = [p[1] for p in visible_pts]
            pad = 0.35 * max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
            x0 = max(0, int(min(xs) - pad))
            y0 = max(0, int(min(ys) - pad))
            x1 = min(w, int(max(xs) + pad))
            y1 = min(h, int(max(ys) + pad))
            if x1 > x0 and y1 > y0:
                img = img[y0:y1, x0:x1]
                pts = [(x - x0, y - y0) for x, y in pts]
                h, w = img.shape[:2]

    for a, b in SKELETON:
        if vis[a] > 0 and vis[b] > 0:
            color = (0, 255, 0) if a < 4 and b < 4 else ((255, 200, 0) if a >= 4 and b >= 4 else (200, 200, 200))
            cv2.line(img, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])), color, 4)

    for i, (x, y) in enumerate(pts):
        if vis[i] <= 0:
            continue
        cv2.circle(img, (int(x), int(y)), 10, KP_COLORS_BGR[i], -1)
        cv2.circle(img, (int(x), int(y)), 10, (0, 0, 0), 2)
        cv2.putText(img, str(i), (int(x) + 12, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(img, str(i), (int(x) + 12, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    scale = thumb_size / max(w, h)
    thumb = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.full((thumb_size, thumb_size, 3), 40, dtype=np.uint8)
    y0 = (thumb_size - thumb.shape[0]) // 2
    x0 = (thumb_size - thumb.shape[1]) // 2
    canvas[y0 : y0 + thumb.shape[0], x0 : x0 + thumb.shape[1]] = thumb
    return canvas


def main() -> None:
    args = parse_args()
    thumbs: list[tuple[str, np.ndarray]] = []

    for json_str, images_root_str in args.source:
        coco = json.loads(Path(json_str).read_text(encoding="utf-8"))
        cat_by_id = {int(c["id"]): str(c.get("name", "")) for c in coco.get("categories", [])}
        images_by_id = {int(im["id"]): im for im in coco.get("images", [])}
        images_root = Path(images_root_str)

        for ann in coco.get("annotations", []):
            if cat_by_id.get(int(ann.get("category_id", -1))) != args.keypoint_label:
                continue
            if "keypoints" not in ann:
                continue
            image = images_by_id.get(int(ann["image_id"]))
            if image is None:
                continue
            img_path = _resolve_image(images_root, str(image["file_name"]))
            if img_path is None:
                print(f"WARN: could not resolve {image['file_name']} under {images_root}")
                continue
            thumb = render_one(img_path, ann["keypoints"], args.thumb_size, args.crop_to_cube)
            if thumb is not None:
                thumbs.append((img_path.name, thumb))

    if not thumbs:
        print("No labeled images found.")
        return

    thumbs = thumbs[args.skip :]
    if len(thumbs) > args.max_images:
        thumbs = thumbs[: args.max_images]

    cols = args.cols
    rows = math.ceil(len(thumbs) / cols)
    sheet = np.full((rows * args.thumb_size, cols * args.thumb_size, 3), 20, dtype=np.uint8)
    for idx, (_name, thumb) in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet[
            r * args.thumb_size : (r + 1) * args.thumb_size,
            c * args.thumb_size : (c + 1) * args.thumb_size,
        ] = thumb

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Wrote contact sheet with {len(thumbs)} images to {args.output}")
    print("Legend: kp0-3 = front face (green edges), kp4-7 = back face (cyan edges), gray = front-to-back connectors.")
    print("Look for: front-face color/number pattern (0=red,1=orange,2=yellow,3=green corner) landing on the same relative corner every time, and no self-crossing edges.")


if __name__ == "__main__":
    main()

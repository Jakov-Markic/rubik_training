from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
SHARED_DATA = ROOT.parent / "shared_datasets"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Pseudo-label unannotated real_cube images with a trained keypoint model.')
    parser.add_argument('--model', type=Path, required=True, help='Trained pose model checkpoint (.pt)')
    parser.add_argument('--source', type=Path, default=SHARED_DATA / 'detect_dataset_final' / 'images', help='Folder containing train/val image splits')
    parser.add_argument('--output', type=Path, default=SHARED_DATA / 'detect_dataset_final' / 'pseudo_labels', help='Where to write generated labels')
    parser.add_argument('--imgsz', type=int, default=320, help='Inference image size (320 = what the app runs and v8+ are trained at)')
    parser.add_argument('--conf', type=float, default=0.20, help='Minimum confidence threshold for detections')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val'], help='Which split to pseudo-label')
    parser.add_argument(
        '--flat',
        action='store_true',
        help=(
            'Treat --source as a flat folder of images directly (e.g. video_frames/ from '
            'extract_video_frames.py), instead of expecting a train/val split subfolder. '
            'Also skips the real_cube_ filename filter used for detect_dataset_final.'
        ),
    )
    return parser.parse_args()


def _write_pose_label(path: Path, cx: float, cy: float, w: float, h: float, keypoints_xy: np.ndarray, keypoint_conf: np.ndarray, keypoint_count: int) -> None:
    values = [0, cx, cy, w, h]
    for i in range(keypoint_count):
        x = float(keypoints_xy[i, 0])
        y = float(keypoints_xy[i, 1])
        v = 2 if float(keypoint_conf[i]) > 0.25 else 0
        values.extend([x, y, v])
    path.write_text(' '.join(str(v) for v in values) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f'Model not found: {args.model}')
    image_dir = args.source if args.flat else args.source / args.split
    if not image_dir.exists():
        raise FileNotFoundError(f'Image split not found: {image_dir}')

    model = YOLO(str(args.model))
    image_paths = sorted(image_dir.glob('*'))
    image_paths = [p for p in image_paths if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}]

    out_labels = args.output / 'labels' / args.split
    out_images = args.output / 'images' / args.split
    out_labels.mkdir(parents=True, exist_ok=True)
    out_images.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        if not args.flat and not image_path.name.startswith('real_cube_'):
            continue

        results = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            verbose=False,
            stream=False,
        )
        if not results or len(results) == 0:
            continue

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue

        conf_tensor = boxes.conf
        if hasattr(conf_tensor, 'detach'):
            conf_tensor = conf_tensor.detach().cpu()
        best_idx = int(np.argmax(np.asarray(conf_tensor, dtype=np.float32)))
        best_box = boxes[best_idx]
        best_xywhn = np.asarray(best_box.xywhn.detach().cpu(), dtype=np.float32).reshape(-1)
        cx, cy, w, h = best_xywhn

        if result.keypoints is None or result.keypoints.xy is None or len(result.keypoints.xy) == 0:
            continue

        image_h, image_w = map(int, result.orig_shape[:2])
        keypoints_xy = np.asarray(result.keypoints.xy[best_idx].detach().cpu(), dtype=np.float32)
        keypoint_conf = np.asarray(result.keypoints.conf[best_idx].detach().cpu(), dtype=np.float32)

        keypoint_count = min(8, len(keypoints_xy))
        keypoints_xy = keypoints_xy[:keypoint_count]
        keypoint_conf = keypoint_conf[:keypoint_count]
        if image_w > 0 and image_h > 0:
            keypoints_xy = keypoints_xy / np.array([image_w, image_h], dtype=np.float32)

        label_path = out_labels / f'{image_path.stem}.txt'
        _write_pose_label(label_path, float(cx), float(cy), float(w), float(h), keypoints_xy, keypoint_conf, keypoint_count)

        target_image = out_images / image_path.name
        if not target_image.exists():
            target_image.write_bytes(image_path.read_bytes())

    print(f'Pseudo labels written to: {out_labels}')


if __name__ == '__main__':
    main()

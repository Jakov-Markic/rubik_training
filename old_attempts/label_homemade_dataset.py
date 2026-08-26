import argparse
import random
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
RAW_IMAGES_DIR = ROOT / 'homemade_dataset'
OUTPUT_DATASET_DIR = ROOT / 'homemade_labeled_dataset'
DEFAULT_WEIGHTS = ROOT / 'runs' / 'detect' / 'rubiks_cube_detector_final-2' / 'weights' / 'best.pt'


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _ensure_structure(root: Path) -> None:
    for split in ('train', 'val'):
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (root / 'labels' / split).mkdir(parents=True, exist_ok=True)


def _collect_images(path: Path) -> list[Path]:
    allowed = {'.jpg', '.jpeg', '.png', '.webp'}
    return sorted([p for p in path.glob('*') if p.suffix.lower() in allowed])


def _write_label(path: Path, cx: float, cy: float, w: float, h: float) -> None:
    path.write_text(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Auto-label homemade cube images into YOLO detect format.'
    )
    parser.add_argument('--source', type=Path, default=RAW_IMAGES_DIR)
    parser.add_argument('--output', type=Path, default=OUTPUT_DATASET_DIR)
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.10)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--train-ratio', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if not args.source.exists():
        raise FileNotFoundError(f'Source folder not found: {args.source}')
    if not args.weights.exists():
        raise FileNotFoundError(f'Weights not found: {args.weights}')

    images = _collect_images(args.source)
    if not images:
        raise RuntimeError(f'No images found in: {args.source}')

    _reset_dir(args.output)
    _ensure_structure(args.output)

    rng = random.Random(args.seed)
    shuffled = images[:]
    rng.shuffle(shuffled)

    train_cutoff = int(len(shuffled) * args.train_ratio)
    train_set = set(shuffled[:train_cutoff])

    model = YOLO(str(args.weights))
    predictions = model.predict(
        source=[str(p) for p in shuffled],
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        verbose=False,
    )

    labeled = 0
    skipped = 0

    for image_path, prediction in zip(shuffled, predictions):
        split = 'train' if image_path in train_set else 'val'
        dst_image = args.output / 'images' / split / image_path.name
        shutil.copy2(image_path, dst_image)

        boxes = prediction.boxes
        if boxes is None or len(boxes) == 0:
            skipped += 1
            continue

        confidences = boxes.conf.tolist()
        best_idx = max(range(len(confidences)), key=lambda idx: confidences[idx])
        best_xywhn = boxes.xywhn[best_idx].tolist()

        cx, cy, w, h = [float(v) for v in best_xywhn]
        label_path = args.output / 'labels' / split / f'{image_path.stem}.txt'
        _write_label(label_path, cx, cy, w, h)
        labeled += 1

    print('Homemade auto-labeling complete:')
    print(f'  images total: {len(shuffled)}')
    print(f'  labeled:      {labeled}')
    print(f'  skipped:      {skipped}')
    print(f'  output:       {args.output}')


if __name__ == '__main__':
    main()

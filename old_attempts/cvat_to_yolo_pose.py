from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert a CVAT COCO keypoints export into YOLO-pose labels for the existing training pipeline.'
    )
    parser.add_argument('--cvat-json', required=True, help='Path to the exported COCO keypoints JSON file')
    parser.add_argument('--images-root', required=True, help='Root folder that contains the source images referenced by the export')
    parser.add_argument('--output-root', required=True, help='Directory where train/val images and labels will be written')
    parser.add_argument('--num-keypoints', type=int, default=7, help='Number of keypoints per annotation (default: 7)')
    parser.add_argument('--train-ratio', type=float, default=0.9, help='Fraction of samples to place in train split')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for deterministic split')
    return parser.parse_args()


def load_coco(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def resolve_image_path(images_root: Path, image_info: dict[str, Any]) -> Path:
    file_name = image_info.get('file_name', '')
    candidates = [
        images_root / file_name,
        images_root / Path(file_name).name,
        Path(file_name),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'Could not find image for {file_name} under {images_root}')


def normalize_bbox(x: float, y: float, w: float, h: float, image_w: float, image_h: float) -> tuple[float, float, float, float]:
    return (
        (x + w / 2.0) / image_w,
        (y + h / 2.0) / image_h,
        max(1e-6, w / image_w),
        max(1e-6, h / image_h),
    )


def derive_bbox_from_keypoints(keypoints: list[float], image_w: float, image_h: float) -> tuple[float, float, float, float]:
    xs = [keypoints[i] for i in range(0, len(keypoints), 3)]
    ys = [keypoints[i + 1] for i in range(0, len(keypoints), 3)]
    visible = [(x, y) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if not visible:
        return (0.5, 0.5, 0.2, 0.2)

    min_x = min(x for x, _ in visible)
    max_x = max(x for x, _ in visible)
    min_y = min(y for _, y in visible)
    max_y = max(y for _, y in visible)
    x_center = (min_x + max_x) / 2.0
    y_center = (min_y + max_y) / 2.0
    width = max(1e-6, max_x - min_x)
    height = max(1e-6, max_y - min_y)
    return (
        x_center / image_w,
        y_center / image_h,
        width / image_w,
        height / image_h,
    )


def build_yolo_pose_line(annotation: dict[str, Any], image_info: dict[str, Any], num_keypoints: int) -> str:
    image_w = float(image_info.get('width', 1))
    image_h = float(image_info.get('height', 1))
    keypoints = annotation.get('keypoints', [])
    if len(keypoints) < num_keypoints * 3:
        raise ValueError(f'Annotation has only {len(keypoints)} values; expected at least {num_keypoints * 3}')

    bbox = annotation.get('bbox')
    if bbox is not None and len(bbox) >= 4:
        x, y, w, h = [float(v) for v in bbox[:4]]
        box = normalize_bbox(x, y, w, h, image_w, image_h)
    else:
        box = derive_bbox_from_keypoints(keypoints, image_w, image_h)

    parts = ["0", f"{box[0]:.6f}", f"{box[1]:.6f}", f"{box[2]:.6f}", f"{box[3]:.6f}"]

    for idx in range(num_keypoints):
        x = float(keypoints[idx * 3])
        y = float(keypoints[idx * 3 + 1])
        visibility = int(keypoints[idx * 3 + 2])
        if image_w > 0 and image_h > 0:
            x_norm = x / image_w
            y_norm = y / image_h
        else:
            x_norm = 0.0
            y_norm = 0.0
        parts.extend([f"{x_norm:.6f}", f"{y_norm:.6f}", str(visibility)])

    return ' '.join(parts) + '\n'


def write_data_yaml(output_root: Path, num_keypoints: int) -> None:
    data_yaml = output_root / 'data.yaml'
    content = (
        'path: ' + str(output_root.resolve()) + '\n'
        'train: images/train\n'
        'val: images/val\n'
        'nc: 1\n'
        'names:\n'
        '  0: cube\n'
        f'kpt_shape: [{num_keypoints}, 3]\n'
    )
    data_yaml.write_text(content, encoding='utf-8')


def main() -> None:
    args = parse_args()
    cvat_json = Path(args.cvat_json).resolve()
    images_root = Path(args.images_root).resolve()
    output_root = Path(args.output_root).resolve()

    if not cvat_json.exists():
        raise FileNotFoundError(f'CVAT JSON not found: {cvat_json}')
    if not images_root.exists():
        raise FileNotFoundError(f'Images root not found: {images_root}')

    coco = load_coco(cvat_json)
    image_infos = {image['id']: image for image in coco.get('images', [])}
    annotations = coco.get('annotations', [])

    if not annotations:
        raise ValueError('No annotations found in CVAT export')

    random.seed(args.seed)
    random.shuffle(annotations)
    split_idx = max(1, int(len(annotations) * args.train_ratio))
    train_annotations = annotations[:split_idx]
    val_annotations = annotations[split_idx:]

    for split_name, split_annotations in [('train', train_annotations), ('val', val_annotations)]:
        (output_root / 'images' / split_name).mkdir(parents=True, exist_ok=True)
        (output_root / 'labels' / split_name).mkdir(parents=True, exist_ok=True)

    for split_name, split_annotations in [('train', train_annotations), ('val', val_annotations)]:
        for ann in split_annotations:
            image_id = ann.get('image_id')
            if image_id is None:
                continue
            image_info = image_infos.get(image_id)
            if image_info is None:
                continue
            source_image = resolve_image_path(images_root, image_info)
            dest_image = output_root / 'images' / split_name / source_image.name
            if not dest_image.exists():
                shutil.copy2(source_image, dest_image)

            label_path = output_root / 'labels' / split_name / (source_image.stem + '.txt')
            label_text = build_yolo_pose_line(ann, image_info, args.num_keypoints)
            label_path.write_text(label_text, encoding='utf-8')

    write_data_yaml(output_root, args.num_keypoints)
    print(f'Wrote {len(train_annotations)} train and {len(val_annotations)} val samples to {output_root}')


if __name__ == '__main__':
    main()

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


def sort_points_clockwise(pts):
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    idx = np.argsort(angles)
    return pts[idx]


def find_cube_contour(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def write_detect_label(label_path, contour, image_width, image_height):
    x, y, w, h = cv2.boundingRect(contour)
    cx = x + w / 2.0
    cy = y + h / 2.0
    label = [0, cx / image_width, cy / image_height, w / image_width, h / image_height]
    with open(label_path, 'w') as f:
        f.write(' '.join(f'{v:.6f}' for v in label))


def write_obb_label(label_path, contour, image_width, image_height):
    rect = cv2.minAreaRect(contour)
    pts = cv2.boxPoints(rect)
    pts = sort_points_clockwise(pts)
    normalized = []
    for px, py in pts:
        normalized.append(px / image_width)
        normalized.append(py / image_height)
    label = [0] + normalized
    with open(label_path, 'w') as f:
        f.write(' '.join(f'{v:.6f}' for v in label))


def create_dataset(input_images, output_root, task, train_fraction=0.8, seed=42):
    output_root = Path(output_root)
    images_root = output_root / 'images'
    labels_root = output_root / 'labels'
    for subdir in ['train', 'val']:
        (images_root / subdir).mkdir(parents=True, exist_ok=True)
        (labels_root / subdir).mkdir(parents=True, exist_ok=True)

    random.Random(seed).shuffle(input_images)
    split_index = int(len(input_images) * train_fraction)
    splits = [('train', input_images[:split_index]), ('val', input_images[split_index:])]

    failed = []
    for split_name, images in splits:
        print(f'Processing {len(images)} images for {split_name}')
        for image_path in images:
            img = cv2.imread(str(image_path))
            if img is None:
                failed.append((image_path, 'read_failed'))
                continue
            contour = find_cube_contour(img)
            if contour is None or cv2.contourArea(contour) < 100:
                failed.append((image_path, 'no_contour'))
                contour = np.array([[[0, 0]], [[img.shape[1], 0]], [[img.shape[1], img.shape[0]]], [[0, img.shape[0]]]])
            label_name = image_path.stem + '.txt'
            label_path = labels_root / split_name / label_name
            if task == 'detect':
                write_detect_label(label_path, contour, img.shape[1], img.shape[0])
            else:
                write_obb_label(label_path, contour, img.shape[1], img.shape[0])

            dst_image_path = images_root / split_name / image_path.name
            shutil.copy2(image_path, dst_image_path)

    print('\nFinished dataset creation.')
    if failed:
        print(f'Warning: {len(failed)} files could not be processed cleanly.')
        for fp, reason in failed[:10]:
            print(f'  {fp.name}: {reason}')
        if len(failed) > 10:
            print(f'  ... plus {len(failed) - 10} more')

    data_yaml = {
        'path': str(output_root.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,
        'names': ['cube'],
    }
    try:
        import yaml
    except ImportError:
        raise RuntimeError('PyYAML is required to write the dataset YAML. Install with pip install pyyaml')
    yaml_path = output_root / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f)
    print(f'Wrote data config: {yaml_path}')
    print(f'Output dataset root: {output_root}')
    return output_root


def train_yolo(data_yaml, model_weights, device, epochs, imgsz, batch, name, task):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('Ultralytics is required to train. Install with pip install ultralytics') from exc

    print('\nStarting YOLO training...')
    print(f'  Dataset: {data_yaml}')
    print(f'  Weights: {model_weights}')
    print(f'  Device: {device}')
    print(f'  Task: {task}')
    print(f'  Epochs: {epochs}, Batch: {batch}, Image Size: {imgsz}')

    model = YOLO(model_weights)
    results = model.train(
        data=str(data_yaml),
        task=task,
        epochs=epochs,
        resume=True,
        imgsz=imgsz,
        batch=batch,
        name=name,
        device=device,
        patience=10,
        pretrained=True,
        workers=0,
        verbose=True,
    )

    print('\nTraining complete!')
    print(f'Best model saved at: {results.best}')
    return results


def parse_device(device_arg):
    import torch
    if device_arg is not None:
        return device_arg
    if torch.cuda.is_available():
        return '0'
    return 'cpu'


def main():
    parser = argparse.ArgumentParser(description='Prepare YOLO dataset and train a YOLOv26 model on the Rubik cube images.')
    parser.add_argument('--input-images', default='rubiks_cube_data/training/training/images', help='Path to source images')
    parser.add_argument('--output-root', default='detect_dataset', help='Output dataset root directory')
    parser.add_argument('--task', choices=['detect', 'obb'], default='detect', help='Create a detection or OBB dataset')
    parser.add_argument('--model-weights', default='yolo26n.pt', help='Pretrained YOLOv26 weights file')
    parser.add_argument('--epochs', type=int, default=40, help='Training epochs')
    parser.add_argument('--batch', type=int, default=16, help='Training batch size')
    parser.add_argument('--imgsz', type=int, default=640, help='Training image size')
    parser.add_argument('--device', default=None, help='Device for training, e.g. 0, 1 or cpu')
    parser.add_argument('--name', default='rubiks_cube_yolo26', help='YOLO training run name')
    parser.add_argument('--train-fraction', type=float, default=0.8, help='Fraction of images used for training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for train/val split')
    parser.add_argument('--skip-training', action='store_true', help='Only prepare the dataset, do not train')
    args = parser.parse_args()

    input_path = Path(args.input_images)
    if not input_path.exists():
        raise FileNotFoundError(f'Input images folder not found: {input_path}')

    images = sorted(input_path.glob('*.jpg'))
    if not images:
        raise RuntimeError(f'No JPG images found in {input_path}')

    if args.task == 'obb' and args.output_root == 'detect_dataset':
        args.output_root = 'obb_dataset'

    print(f'Creating {args.task} dataset from {len(images)} images')
    print(f'Input folder: {input_path}')
    print(f'Output root: {args.output_root}')
    output_root = create_dataset(images, args.output_root, args.task, args.train_fraction, args.seed)

    if args.skip_training:
        print('\nDataset prepared. Skipping training as requested.')
        sys.exit(0)

    device = parse_device(args.device)
    train_yolo(data_yaml=output_root / 'data.yaml', model_weights=args.model_weights, device=device, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, name=args.name, task=args.task)


if __name__ == '__main__':
    main()

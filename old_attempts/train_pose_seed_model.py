from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train a pose model on the current keypoint dataset.')
    parser.add_argument('--data', type=Path, default=ROOT / 'pose_dataset' / 'data.yaml', help='Path to dataset YAML')
    parser.add_argument('--model', type=str, default='yolov8n-pose.pt', help='Base model checkpoint to fine-tune')
    parser.add_argument('--epochs', type=int, default=80, help='Number of epochs to train')
    parser.add_argument('--imgsz', type=int, default=640, help='Model image size')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', type=str, default='0', help='CUDA device or cpu')
    parser.add_argument('--project', type=str, default='runs/pose', help='Training output directory')
    parser.add_argument('--name', type=str, default='seed_pose_model', help='Run name')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f'Dataset YAML not found: {args.data}')

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        cos_lr=True,
        patience=20,
        pretrained=True,
        verbose=True,
    )

    print(f'Training finished. Output in: {Path(args.project) / args.name}')


if __name__ == '__main__':
    main()

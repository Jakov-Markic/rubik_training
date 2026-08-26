from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final 8-keypoint YOLO pose model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "pose_dataset_combined_cvat_8pt" / "data.yaml",
        help="YOLO pose dataset YAML",
    )
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt", help="Base pose checkpoint")
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/pose")
    parser.add_argument("--name", type=str, default="cube_corners_8pt_final")
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--degrees", type=float, default=18.0, help="Random rotation augmentation in degrees")
    parser.add_argument("--translate", type=float, default=0.08, help="Random translation augmentation")
    parser.add_argument("--scale", type=float, default=0.25, help="Random scale augmentation")
    parser.add_argument("--shear", type=float, default=2.0, help="Random shear augmentation in degrees")
    parser.add_argument("--perspective", type=float, default=0.0005, help="Random perspective augmentation")
    parser.add_argument("--mosaic", type=float, default=0.15, help="Mosaic augmentation probability")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp augmentation probability")
    parser.add_argument("--erasing", type=float, default=0.1, help="Random erasing probability")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV hue augmentation")
    parser.add_argument("--hsv-s", type=float, default=0.5, help="HSV saturation augmentation")
    parser.add_argument("--hsv-v", type=float, default=0.35, help="HSV value augmentation")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Ultralytics optimizer name")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--close-mosaic", type=int, default=20, help="Disable mosaic for final epochs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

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
        patience=args.patience,
        pretrained=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        mosaic=args.mosaic,
        mixup=args.mixup,
        erasing=args.erasing,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        fliplr=0.0,
        flipud=0.0,
        close_mosaic=args.close_mosaic,
        verbose=True,
    )

    print(f"Training finished. Output in: {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()

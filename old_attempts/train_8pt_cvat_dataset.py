from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare merged 8-keypoint dataset from CVAT exports and train YOLO pose model."
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Rebuild merged COCO + YOLO pose dataset before training.",
    )
    parser.add_argument(
        "--real-life-json",
        type=Path,
        default=ROOT / "real_keypoints" / "annotations" / "person_keypoints_default.json",
        help="COCO keypoints JSON for homemade_dataset images.",
    )
    parser.add_argument(
        "--real-life-images",
        type=Path,
        default=ROOT / "homemade_dataset",
        help="Image root for real-life JSON.",
    )
    parser.add_argument(
        "--real-cube-json",
        type=Path,
        default=ROOT / "keypoints2" / "annotations" / "person_keypoints_default.json",
        help="COCO keypoints JSON for detect_dataset_final pseudo_labels images.",
    )
    parser.add_argument(
        "--real-cube-images",
        type=Path,
        default=ROOT / "detect_dataset_final" / "pseudo_labels" / "images" / "train",
        help="Image root for real-cube JSON.",
    )
    parser.add_argument(
        "--merged-output-root",
        type=Path,
        default=ROOT / "combined_cvat_keypoints",
        help="Where merged COCO dataset is written.",
    )
    parser.add_argument(
        "--pose-output-root",
        type=Path,
        default=ROOT / "pose_dataset_combined_cvat_8pt",
        help="Where YOLO pose dataset is written.",
    )
    parser.add_argument(
        "--include-kaggle",
        action="store_true",
        help="Pseudo-label Kaggle images, merge them with corrected CVAT data, and train on the combined dataset.",
    )
    parser.add_argument(
        "--kaggle-images-root",
        type=Path,
        default=ROOT / "rubiks_cube_data",
        help="Root folder of the Kaggle Rubik images.",
    )
    parser.add_argument(
        "--kaggle-model",
        type=Path,
        default=ROOT / "runs" / "pose" / "runs" / "pose" / "seed_8pt_homemade" / "weights" / "best.pt",
        help="Pose checkpoint used to pseudo-label Kaggle images.",
    )
    parser.add_argument(
        "--kaggle-pseudo-root",
        type=Path,
        default=ROOT / "kaggle_pseudo",
        help="Where pseudo-labeled Kaggle images and COCO JSON are written.",
    )
    parser.add_argument(
        "--final-merged-output-root",
        type=Path,
        default=ROOT / "combined_cvat_kaggle_keypoints",
        help="Where the merged CVAT+Kaggle COCO dataset is written.",
    )
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt")
    parser.add_argument("--project", type=str, default="runs/pose")
    parser.add_argument("--name", type=str, default="cube_corners_8pt_cvat_only")
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--degrees", type=float, default=18.0)
    parser.add_argument("--translate", type=float, default=0.08)
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--shear", type=float, default=2.0)
    parser.add_argument("--perspective", type=float, default=0.0005)
    parser.add_argument("--mosaic", type=float, default=0.15)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--erasing", type=float, default=0.1)
    parser.add_argument("--hsv-h", type=float, default=0.015)
    parser.add_argument("--hsv-s", type=float, default=0.5)
    parser.add_argument("--hsv-v", type=float, default=0.35)
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--close-mosaic", type=int, default=20)
    return parser.parse_args()


def _run(cmd: list[str]) -> None:
    print("RUN:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()

    if args.prepare:
        _run(
            [
                sys.executable,
                str(ROOT / "merge_coco_keypoints_datasets.py"),
                "--input-json",
                str(args.real_life_json),
                "--images-root",
                str(args.real_life_images),
                "--dataset-tag",
                "real_life",
                "--input-json",
                str(args.real_cube_json),
                "--images-root",
                str(args.real_cube_images),
                "--dataset-tag",
                "real_cube",
                "--output-root",
                str(args.merged_output_root),
                "--cube-label",
                "cube",
                "--keypoint-label",
                "cube_corners",
            ]
        )

        coco_json = args.merged_output_root / "annotations" / "merged_keypoints.json"
        images_root = args.merged_output_root / "images" / "all"

        if args.include_kaggle:
            _run(
                [
                    sys.executable,
                    str(ROOT / "pseudo_label_kaggle_to_coco.py"),
                    "--model",
                    str(args.kaggle_model),
                    "--images-root",
                    str(args.kaggle_images_root),
                    "--output-json",
                    str(args.kaggle_pseudo_root / "annotations" / "kaggle_keypoints_pseudo.json"),
                    "--output-images",
                    str(args.kaggle_pseudo_root / "images" / "all"),
                    "--imgsz",
                    str(args.imgsz),
                    "--conf",
                    "0.20",
                    "--kp-conf",
                    "0.25",
                    "--num-keypoints",
                    "8",
                ]
            )

            _run(
                [
                    sys.executable,
                    str(ROOT / "merge_coco_keypoints_datasets.py"),
                    "--input-json",
                    str(args.merged_output_root / "annotations" / "merged_keypoints.json"),
                    "--images-root",
                    str(args.merged_output_root / "images" / "all"),
                    "--dataset-tag",
                    "cvat_merged",
                    "--input-json",
                    str(args.kaggle_pseudo_root / "annotations" / "kaggle_keypoints_pseudo.json"),
                    "--images-root",
                    str(args.kaggle_pseudo_root / "images" / "all"),
                    "--dataset-tag",
                    "kaggle",
                    "--output-root",
                    str(args.final_merged_output_root),
                    "--cube-label",
                    "cube",
                    "--keypoint-label",
                    "cube_corners",
                ]
            )

            coco_json = args.final_merged_output_root / "annotations" / "merged_keypoints.json"
            images_root = args.final_merged_output_root / "images" / "all"

        _run(
            [
                sys.executable,
                str(ROOT / "coco_keypoints_to_yolo_pose.py"),
                "--coco-json",
                str(coco_json),
                "--images-root",
                str(images_root),
                "--output-root",
                str(args.pose_output_root),
                "--keypoint-label",
                "cube_corners",
                "--num-keypoints",
                "8",
                "--train-ratio",
                "0.9",
                "--seed",
                "42",
            ]
        )

    data_yaml = args.pose_output_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}. Run with --prepare once first."
        )

    _run(
        [
            sys.executable,
            str(ROOT / "train_pose_8pt_final.py"),
            "--data",
            str(data_yaml),
            "--model",
            args.model,
            "--epochs",
            str(args.epochs),
            "--imgsz",
            str(args.imgsz),
            "--batch",
            str(args.batch),
            "--device",
            args.device,
            "--project",
            args.project,
            "--name",
            args.name,
            "--patience",
            str(args.patience),
            "--degrees",
            str(args.degrees),
            "--translate",
            str(args.translate),
            "--scale",
            str(args.scale),
            "--shear",
            str(args.shear),
            "--perspective",
            str(args.perspective),
            "--mosaic",
            str(args.mosaic),
            "--mixup",
            str(args.mixup),
            "--erasing",
            str(args.erasing),
            "--hsv-h",
            str(args.hsv_h),
            "--hsv-s",
            str(args.hsv_s),
            "--hsv-v",
            str(args.hsv_v),
            "--optimizer",
            args.optimizer,
            "--lr0",
            str(args.lr0),
            "--close-mosaic",
            str(args.close_mosaic),
        ]
    )


if __name__ == "__main__":
    main()

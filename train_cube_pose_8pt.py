from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.mobile_optimizer import optimize_for_mobile
from ultralytics import YOLO

from cube_geometry import NUM_KEYPOINTS


ROOT = Path(__file__).resolve().parent
# Dataset folders (raw CVAT sources + merged/YOLO outputs) live in shared_datasets/,
# a sibling of rubik_training/ and rubik_training_cpp/, so both the Python and C++
# pipelines read/write the same data instead of each keeping their own copy.
SHARED_DATA = ROOT.parent / "shared_datasets"
# NOTE: the Flutter app loads a TFLite model (assets/models/cube_pose_8pt.tflite),
# not the PyTorch/.ptl export this script can optionally produce. TFLite export
# only works on Linux/macOS (see colab_export_tflite.py) - this PyTorch export is
# just a local convenience artifact, not part of the deployment path.
PYTORCH_EXPORT_DIR = ROOT / "exported"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the single-stage 8-keypoint cube-corner YOLO-pose model from the "
            "CVAT-labeled datasets (real_keypoints + keypoints2) and export it for Flutter."
        )
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Rebuild the merged COCO + YOLO pose dataset before training.",
    )
    parser.add_argument(
        "--home-json",
        type=Path,
        default=SHARED_DATA / "real_keypoints" / "annotations" / "person_keypoints_default.json",
        help="COCO keypoints JSON for homemade_dataset images (file names starting with 'home').",
    )
    parser.add_argument(
        "--home-images",
        type=Path,
        default=SHARED_DATA / "homemade_dataset",
        help="Image root for --home-json.",
    )
    parser.add_argument(
        "--cube-json",
        type=Path,
        default=SHARED_DATA / "keypoints2" / "annotations" / "person_keypoints_default.json",
        help="COCO keypoints JSON for the detect_dataset_final real_cube images.",
    )
    parser.add_argument(
        "--cube-images",
        type=Path,
        default=SHARED_DATA / "detect_dataset_final" / "pseudo_labels" / "images" / "train",
        help="Image root for --cube-json.",
    )
    parser.add_argument(
        "--extra-json",
        action="append",
        default=[],
        help=(
            "Additional COCO keypoints JSON to merge in (e.g. newly CVAT-labeled video "
            "frames). Repeatable; pair each with a matching --extra-images in the same order."
        ),
    )
    parser.add_argument(
        "--extra-images",
        action="append",
        default=[],
        help="Image root for the corresponding --extra-json (same order, one per --extra-json).",
    )
    parser.add_argument(
        "--merged-output-root",
        type=Path,
        default=SHARED_DATA / "combined_cvat_keypoints",
        help="Where the merged COCO dataset is written.",
    )
    parser.add_argument(
        "--pose-output-root",
        type=Path,
        default=SHARED_DATA / "pose_dataset_combined_cvat_8pt",
        help="Where the YOLO pose dataset is written.",
    )
    parser.add_argument(
        "--group-window",
        action="append",
        default=None,
        metavar="TAG=N",
        help=(
            "--prepare: split numbered photo sets that are not video clips into blocks of N "
            "for the train/val split (see coco_keypoints_to_yolo_pose.py). Default: real_cube=10."
        ),
    )
    parser.add_argument(
        "--test-group",
        action="append",
        default=[],
        metavar="REGEX",
        help="--prepare: groups (e.g. 'extra1/vid3') held out as a test split. Repeatable.",
    )
    parser.add_argument(
        "--frame-split",
        action="store_true",
        help="--prepare: use the old per-frame random split (leaks neighbouring video frames into val).",
    )
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help=(
            "Training resolution. Defaults to the app's input size: v7 was trained at 640 "
            "but runs at 320 on the phone, and its pose mAP50-95 dropped from 0.72 to 0.49 "
            "at 320. Training at the deployed size also makes Ultralytics pick best.pt by "
            "a metric measured at that size."
        ),
    )
    parser.add_argument(
        "--mobile-imgsz",
        type=int,
        default=320,
        help=(
            "Resolution the mobile (Flutter) model is exported and evaluated at. A 640px "
            "YOLO-pose forward pass is too slow for real-time inference on a phone. Must "
            "match RubikDetector.inputSize in solve_my_cube/lib/services/detector_service.dart."
        ),
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n-pose.pt",
        help="Base pose checkpoint to fine-tune from (a previous run's best.pt works too).",
    )
    parser.add_argument("--project", type=str, default="runs/pose")
    parser.add_argument("--name", type=str, default="cube_corners_8pt_cvat_v8")
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument(
        "--degrees",
        type=float,
        default=25.0,
        help=(
            "Max random roll. Labels already span about +-60 deg of roll. Much more than "
            "~30 starts to cross the 45 deg point where the top edge (and so kp0) changes."
        ),
    )
    parser.add_argument("--translate", type=float, default=0.08)
    parser.add_argument("--scale", type=float, default=0.4, help="Zoom range; small and far cubes are a measured weak spot.")
    parser.add_argument("--shear", type=float, default=2.0)
    parser.add_argument("--perspective", type=float, default=0.0005)
    parser.add_argument("--mosaic", type=float, default=0.15)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--erasing", type=float, default=0.1)
    parser.add_argument("--hsv-h", type=float, default=0.015)
    parser.add_argument("--hsv-s", type=float, default=0.5)
    parser.add_argument("--hsv-v", type=float, default=0.45, help="Brightness jitter; dim light is a measured weak spot.")
    parser.add_argument(
        "--fliplr",
        type=float,
        default=0.5,
        help=(
            "Horizontal flip probability. Only used when data.yaml has flip_idx, which "
            "coco_keypoints_to_yolo_pose.py writes for canonical labels."
        ),
    )
    parser.add_argument(
        "--blur-p",
        type=float,
        default=0.15,
        help=(
            "Probability of motion blur, Gaussian blur and JPEG compression, like live "
            "phone preview frames. Needs the albumentations package; 0 disables."
        ),
    )
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--close-mosaic", type=int, default=20)
    parser.add_argument(
        "--export-only",
        action="store_true",
        help=(
            "Skip training; just produce the optional local PyTorch-side export "
            "(see --weights). NOT what the Flutter app loads - see --mobile-imgsz help."
        ),
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Checkpoint to export when --export-only is set. Defaults to the newest <name>/weights/best.pt under runs/.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Don't run the sticker-hit report (evaluate_sticker_hits.py) after training.",
    )
    parser.add_argument(
        "--export-pytorch",
        action="store_true",
        help=(
            "Also produce the local PyTorch-side export after training. Off by default "
            "since the Flutter app loads a TFLite model, not this - see colab_export_tflite.py."
        ),
    )
    return parser.parse_args()


def _run(cmd: list[str]) -> None:
    print("RUN:", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def prepare_dataset(args: argparse.Namespace) -> None:
    if len(args.extra_json) != len(args.extra_images):
        raise ValueError(
            f"--extra-json count ({len(args.extra_json)}) must match "
            f"--extra-images count ({len(args.extra_images)})"
        )

    cmd = [
        sys.executable,
        str(ROOT / "merge_coco_keypoints_datasets.py"),
        "--input-json", str(args.home_json),
        "--images-root", str(args.home_images),
        "--dataset-tag", "real_life",
        "--input-json", str(args.cube_json),
        "--images-root", str(args.cube_images),
        "--dataset-tag", "real_cube",
    ]
    for i, (extra_json, extra_images) in enumerate(zip(args.extra_json, args.extra_images)):
        cmd.extend(
            [
                "--input-json", str(extra_json),
                "--images-root", str(extra_images),
                "--dataset-tag", f"extra{i + 1}",
            ]
        )
    cmd.extend(
        [
            "--output-root", str(args.merged_output_root),
            "--cube-label", "cube",
            "--keypoint-label", "cube_corners",
        ]
    )
    _run(cmd)

    _run(
        [
            sys.executable,
            str(ROOT / "coco_keypoints_to_yolo_pose.py"),
            "--coco-json", str(args.merged_output_root / "annotations" / "merged_keypoints.json"),
            "--images-root", str(args.merged_output_root / "images" / "all"),
            "--output-root", str(args.pose_output_root),
            "--keypoint-label", "cube_corners",
            "--num-keypoints", str(NUM_KEYPOINTS),
            "--train-ratio", "0.9",
            "--seed", "42",
        ]
        + (["--split-mode", "frame"] if args.frame_split else [])
        + [a for w in (args.group_window or ["real_cube=10"]) for a in ("--group-window", w)]
        + [a for t in args.test_group for a in ("--test-group", t)]
    )


def _data_yaml_has_flip_idx(data_yaml: Path) -> bool:
    return any(line.startswith("flip_idx:") for line in data_yaml.read_text(encoding="utf-8").splitlines())


def _blur_augmentations(p: float) -> list | None:
    """Pixel-only Albumentations transforms (keypoints are unaffected)."""
    if p <= 0:
        return None
    try:
        import albumentations as A
    except ImportError:
        print("WARNING: albumentations is not installed, so --blur-p is ignored (pip install albumentations).")
        return None
    return [
        A.MotionBlur(blur_limit=(3, 9), p=p),
        A.GaussianBlur(blur_limit=(3, 7), p=p / 2),
        A.ImageCompression(quality_range=(40, 95), p=p),
    ]


def train(args: argparse.Namespace) -> Path:
    data_yaml = args.pose_output_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Run with --prepare first.")

    fliplr = args.fliplr
    if fliplr > 0 and not _data_yaml_has_flip_idx(data_yaml):
        print("WARNING: data.yaml has no flip_idx (labels not canonical), so fliplr is turned off. Re-run with --prepare.")
        fliplr = 0.0

    extra = {}
    augmentations = _blur_augmentations(args.blur_p)
    if augmentations:
        extra["augmentations"] = augmentations

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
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
        fliplr=fliplr,
        flipud=0.0,
        close_mosaic=args.close_mosaic,
        verbose=True,
        **extra,
    )

    # Ultralytics resolves `project` against its own global runs_dir setting
    # rather than always treating it as given relative to cwd (observed to
    # double e.g. "runs/pose" into "runs/pose/runs/pose" on this machine),
    # so read the actual save_dir it used back off the trainer instead of
    # recomputing the expected path from args.project/args.name ourselves.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished but best checkpoint not found: {best}")
    return best


class PoseSingleBestWrapper(nn.Module):
    """Wraps a raw (exported) YOLO-pose TorchScript model.

    Ultralytics pose export (non-end2end) returns a single raw tensor of shape
    (1, 4 + nc + 3*num_keypoints, num_anchors): box(cx,cy,w,h in pixels),
    sigmoid class confidence, then per-keypoint (x, y, sigmoid visibility) in pixels.

    This wrapper picks the single highest-confidence anchor (one cube per frame,
    single class) and returns a fixed-length, already-normalized flat tensor so
    the Flutter side never has to run NMS or guess the output layout:

        [conf, left, top, width, height,
         kp0_x, kp0_y, kp0_vis, ..., kp7_x, kp7_y, kp7_vis]

    All 29 values are normalized to [0, 1] relative to the square model input.
    """

    def __init__(self, base: torch.jit.ScriptModule, imgsz: int, num_keypoints: int = NUM_KEYPOINTS):
        super().__init__()
        self.base = base
        self.imgsz = float(imgsz)
        self.num_keypoints = num_keypoints

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if isinstance(out, tuple):
            out = out[0]
        out = out[0]  # (4 + 1 + 3*K, A)

        boxes = out[0:4]
        conf = out[4]
        kpts = out[5 : 5 + 3 * self.num_keypoints]

        best_idx = torch.argmax(conf)
        best_conf = conf[best_idx]
        cx = boxes[0, best_idx]
        cy = boxes[1, best_idx]
        w = boxes[2, best_idx]
        h = boxes[3, best_idx]
        kp = kpts[:, best_idx].view(self.num_keypoints, 3)

        s = self.imgsz
        left = (cx - w / 2.0) / s
        top = (cy - h / 2.0) / s
        width_n = w / s
        height_n = h / s

        kx = kp[:, 0] / s
        ky = kp[:, 1] / s
        kv = kp[:, 2]

        head = torch.stack([best_conf, left, top, width_n, height_n])
        kp_flat = torch.stack([kx, ky, kv], dim=1).reshape(-1)
        return torch.cat([head, kp_flat]).view(1, -1)


def export_for_flutter(weights_path: Path, imgsz: int) -> tuple[Path, Path]:
    print(f"Exporting raw TorchScript from: {weights_path}")
    model = YOLO(str(weights_path))
    raw_torchscript = model.export(format="torchscript", imgsz=imgsz, dynamic=False, simplify=True, nms=False)
    raw_torchscript = Path(raw_torchscript)

    base = torch.jit.load(str(raw_torchscript), map_location="cpu")
    base.eval()

    wrapper = PoseSingleBestWrapper(base, imgsz=imgsz, num_keypoints=NUM_KEYPOINTS)
    wrapper.eval()

    example = torch.rand(1, 3, imgsz, imgsz)
    traced = torch.jit.trace(wrapper, example)
    traced = torch.jit.freeze(traced)

    out_dir = weights_path.parent
    out_torchscript = out_dir / "cube_pose_8pt.torchscript"
    traced.save(str(out_torchscript))

    lite_model = optimize_for_mobile(traced)
    out_ptl = out_dir / "cube_pose_8pt.ptl"
    lite_model._save_for_lite_interpreter(str(out_ptl))

    PYTORCH_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    dst_torchscript = PYTORCH_EXPORT_DIR / "cube_pose_8pt.torchscript"
    dst_ptl = PYTORCH_EXPORT_DIR / "cube_pose_8pt.ptl"
    shutil.copy2(out_torchscript, dst_torchscript)
    shutil.copy2(out_ptl, dst_ptl)

    print("Exported PyTorch-side artifacts (NOT used by the Flutter app):")
    print(f"  {dst_torchscript}")
    print(f"  {dst_ptl}")
    print(
        "The Flutter app loads a TFLite model instead. To deploy this checkpoint, "
        "run colab_export_tflite.py on Google Colab (TFLite export needs Linux/macOS) "
        "and copy the resulting cube_pose_8pt.tflite into "
        "solve_my_cube/assets/models/."
    )
    return dst_torchscript, dst_ptl


def find_best_weights(name: str) -> Path | None:
    """Newest <name>/weights/best.pt under runs/, wherever Ultralytics put it."""
    candidates = [p for p in (ROOT / "runs").glob(f"**/{name}/weights/best.pt")]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def sticker_report(best: Path, args: argparse.Namespace) -> None:
    """App-realistic report on val (and test, if present), saved next to the run."""
    from evaluate_sticker_hits import evaluate, print_report

    run_dir = best.parent.parent
    for split in ("val", "test"):
        if not (args.pose_output_root / "images" / split).is_dir():
            continue
        report = evaluate(best, args.pose_output_root, split, args.mobile_imgsz)
        print_report(report)
        (run_dir / f"sticker_report_{split}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def main() -> None:
    args = parse_args()

    if args.prepare:
        prepare_dataset(args)

    if args.export_only:
        weights = args.weights
        if weights is None:
            weights = find_best_weights(args.name) or Path(args.project) / args.name / "weights" / "best.pt"
        if not weights.exists():
            raise FileNotFoundError(f"Checkpoint not found: {weights}")
        export_for_flutter(weights, args.mobile_imgsz)
        return

    best = train(args)
    print(f"Training finished. Best checkpoint: {best}")

    if not args.skip_report:
        sticker_report(best, args)

    if args.export_pytorch:
        export_for_flutter(best, args.mobile_imgsz)

    print(
        "\nTo deploy this checkpoint to the Flutter app:\n"
        "  1. Run export_tflite.py on Linux/macOS, or the cells in colab_export_tflite.py on Colab,\n"
        f"     with this checkpoint: {best}\n"
        "  2. Copy cube_pose_8pt.tflite and model_contract.json to solve_my_cube/assets/models/\n"
    )


if __name__ == "__main__":
    main()

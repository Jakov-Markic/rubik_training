"""App-realistic accuracy report for a cube-pose model.

Runs a checkpoint (.pt) or an exported model (.tflite) on a YOLO-pose split with the
same preprocessing the Flutter app uses (RubikDetector in
solve_my_cube/lib/services/detector_service.dart):

  long side scaled to --imgsz (never upscaled), centred letterbox filled with grey 114,
  RGB / 255, the highest-confidence anchor, then the letterbox undone.

It then answers the question pose mAP doesn't: would the app sample the right
stickers? For each image the 3x3 sticker centres are computed from the predicted and
the labelled front face, and a sticker is a "hit" when the predicted centre is within
half a sticker width of the labelled one.

Failures are also classified by matching the predicted front quad against all 6
labelled faces, 4 rotations and 2 directions:
  rotated     = right face, kp0 on a different corner (the app's grid turns 90/180/270)
  other_face  = the model called a different face "front" (typical near 45 deg views)
  loose       = right face and order, corners just not precise enough

Usage:
  python evaluate_sticker_hits.py --model runs/.../best.pt --data ../shared_datasets/pose_dataset_combined_cvat_8pt
  python evaluate_sticker_hits.py --model cube_pose_8pt.tflite --data ... --split test --json report.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cube_geometry import CUBE_FACES, NUM_KEYPOINTS, mean_edge_length, sticker_centres

LETTERBOX_GREY = 114
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="best.pt checkpoint or .tflite file")
    parser.add_argument("--data", type=Path, required=True, help="YOLO pose dataset root (has images/<split>, labels/<split>)")
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=320, help="Model input size, as RubikDetector.inputSize")
    parser.add_argument("--hit-radius", type=float, default=0.5, help="Hit radius in sticker widths")
    parser.add_argument("--json", type=Path, default=None, help="Write the full report here")
    return parser.parse_args()


# --------------------------------------------------------------------------- model runners


def letterbox(image_bgr: np.ndarray, size: int) -> tuple[np.ndarray, tuple[float, int, int]]:
    """Returns an RGB float32 HWC tensor in [0, 1] and (scale, pad_x, pad_y)."""
    h, w = image_bgr.shape[:2]
    scale = 1.0 if max(h, w) <= size else size / max(h, w)
    cw = min(size, max(1, round(w * scale)))
    ch = min(size, max(1, round(h * scale)))
    resized = cv2.resize(image_bgr, (cw, ch), interpolation=cv2.INTER_LINEAR) if (cw, ch) != (w, h) else image_bgr
    pad_x = (size - cw) // 2
    pad_y = (size - ch) // 2
    canvas = np.full((size, size, 3), LETTERBOX_GREY, dtype=np.uint8)
    canvas[pad_y : pad_y + ch, pad_x : pad_x + cw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb, (scale, pad_x, pad_y)


def _pick_best_anchor(raw: np.ndarray, imgsz: int) -> np.ndarray:
    """raw: (channels, anchors) or (anchors, channels). Returns 8x3 keypoints in input pixels."""
    channels = 5 + 3 * NUM_KEYPOINTS
    raw = np.asarray(raw, dtype=np.float32).squeeze()
    if raw.shape[0] != channels and raw.shape[-1] == channels:
        raw = raw.T
    if raw.shape[0] != channels:
        raise ValueError(f"unexpected model output shape {raw.shape}")
    best = int(np.argmax(raw[4]))
    kpts = raw[5:, best].reshape(NUM_KEYPOINTS, 3).copy()
    # TFLite exports are normalised to [0, 1]; PyTorch outputs are in input pixels.
    if float(np.abs(raw[0:4, best]).max()) <= 2.0:
        kpts[:, :2] *= imgsz
    return kpts


class TorchRunner:
    def __init__(self, path: Path, imgsz: int):
        import torch
        from ultralytics import YOLO

        self.torch = torch
        self.model = YOLO(str(path)).model.float().eval()
        self.imgsz = imgsz

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        x = self.torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
        with self.torch.no_grad():
            out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return _pick_best_anchor(out[0].cpu().numpy(), self.imgsz)


class TFLiteRunner:
    def __init__(self, path: Path, imgsz: int):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # older installs
            from tensorflow.lite.python.interpreter import Interpreter
        self.interpreter = Interpreter(model_path=str(path))
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.nchw = list(self.input["shape"])[1] == 3
        self.imgsz = imgsz

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        x = rgb.transpose(2, 0, 1)[None] if self.nchw else rgb[None]
        self.interpreter.set_tensor(self.input["index"], x.astype(self.input["dtype"]))
        self.interpreter.invoke()
        return _pick_best_anchor(self.interpreter.get_tensor(self.output["index"]), self.imgsz)


def make_runner(path: Path, imgsz: int):
    return TFLiteRunner(path, imgsz) if path.suffix == ".tflite" else TorchRunner(path, imgsz)


# --------------------------------------------------------------------------- scoring


def read_label(path: Path, w: int, h: int) -> np.ndarray | None:
    """First cube in a YOLO pose label file, as 8x3 pixel keypoints."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None
    vals = [float(v) for v in lines[0].split()]
    kp = np.array(vals[5 : 5 + 3 * NUM_KEYPOINTS], dtype=np.float32).reshape(NUM_KEYPOINTS, 3)
    kp[:, 0] *= w
    kp[:, 1] *= h
    return kp


def _quad(kp: np.ndarray, idx) -> list[tuple[float, float]]:
    return [(float(kp[i, 0]), float(kp[i, 1])) for i in idx]


def classify(pred: np.ndarray, gt: np.ndarray) -> str:
    """Which labelled face and corner order is the predicted front closest to?"""
    pred_front = np.array(_quad(pred, range(4)))
    best = (float("inf"), "")
    for face_i, face in enumerate(CUBE_FACES):
        for direction in (1, -1):
            ordered = list(face)[::direction]
            for shift in range(4):
                cand = np.array(_quad(gt, [ordered[(k + shift) % 4] for k in range(4)]))
                err = float(np.linalg.norm(cand - pred_front, axis=1).mean())
                if face_i == 0 and direction == 1 and shift == 0:
                    kind = "loose"
                elif face_i == 0:
                    kind = "rotated"
                else:
                    kind = "other_face"
                if err < best[0]:
                    best = (err, kind)
    return best[1]


def score_image(pred: np.ndarray, gt: np.ndarray, hit_radius: float) -> dict:
    gt_front = _quad(gt, range(4))
    pred_front = _quad(pred, range(4))
    edge = max(1e-6, mean_edge_length(gt_front))
    sticker_w = edge / 3.0
    gt_s = np.array(sticker_centres(gt_front))
    pr_s = np.array(sticker_centres(pred_front))
    hits = int((np.linalg.norm(gt_s - pr_s, axis=1) <= hit_radius * sticker_w).sum())
    front_err = float(np.linalg.norm(gt[:4, :2] - pred[:4, :2], axis=1).mean() / edge)
    back_err = float(np.linalg.norm(gt[4:, :2] - pred[4:, :2], axis=1).mean() / edge)
    return {
        "hits": hits,
        "front_err": front_err,
        "back_err": back_err,
        "failure": None if hits == 9 else classify(pred, gt),
        "min_front_vis": float(pred[:4, 2].min()),
    }


def evaluate(model_path: Path, data: Path, split: str, imgsz: int, hit_radius: float = 0.5) -> dict:
    runner = make_runner(model_path, imgsz)
    image_dir = data / "images" / split
    label_dir = data / "labels" / split
    per_image = {}
    for img_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        label = label_dir / f"{img_path.stem}.txt"
        if not label.exists():
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        gt = read_label(label, w, h)
        if gt is None:
            continue
        rgb, (scale, pad_x, pad_y) = letterbox(image, imgsz)
        kp = runner(rgb)
        kp[:, 0] = (kp[:, 0] - pad_x) / scale
        kp[:, 1] = (kp[:, 1] - pad_y) / scale
        per_image[img_path.name] = score_image(kp, gt, hit_radius)
    return summarise(per_image, model_path, data, split, imgsz)


def _subset(name: str) -> str:
    return name.split("__", 1)[0] if "__" in name else "all"


def summarise(per_image: dict, model_path: Path, data: Path, split: str, imgsz: int) -> dict:
    def block(items: list[dict]) -> dict:
        if not items:
            return {"images": 0}
        hits = sum(r["hits"] for r in items)
        failures = defaultdict(int)
        for r in items:
            if r["failure"]:
                failures[r["failure"]] += 1
        return {
            "images": len(items),
            "sticker_hit_rate": round(hits / (9 * len(items)), 4),
            "all_nine_rate": round(sum(r["hits"] == 9 for r in items) / len(items), 4),
            "front_err_mean": round(float(np.mean([r["front_err"] for r in items])), 4),
            "front_err_median": round(float(np.median([r["front_err"] for r in items])), 4),
            "back_err_mean": round(float(np.mean([r["back_err"] for r in items])), 4),
            "failures": dict(failures),
        }

    subsets = defaultdict(list)
    for name, r in per_image.items():
        subsets[_subset(name)].append(r)
    return {
        "model": str(model_path),
        "data": str(data),
        "split": split,
        "imgsz": imgsz,
        "overall": block(list(per_image.values())),
        "by_source": {k: block(v) for k, v in sorted(subsets.items())},
        "per_image": per_image,
    }


def print_report(report: dict) -> None:
    o = report["overall"]
    print(f"\nSticker-hit report: {report['model']} on {report['split']} at {report['imgsz']} px")
    if not o.get("images"):
        print("  no labelled images found")
        return
    print(
        f"  images {o['images']}  sticker hits {o['sticker_hit_rate']:.1%}  all 9 correct {o['all_nine_rate']:.1%}  "
        f"front err {o['front_err_mean']:.3f} (median {o['front_err_median']:.3f}) edges  back err {o['back_err_mean']:.3f}"
    )
    print(f"  failures: {o['failures']}")
    for name, b in report["by_source"].items():
        if b.get("images"):
            print(f"  {name:<12} n={b['images']:<4} hits {b['sticker_hit_rate']:.1%}  all-9 {b['all_nine_rate']:.1%}  front err {b['front_err_mean']:.3f}")


def main() -> None:
    args = parse_args()
    report = evaluate(args.model, args.data, args.split, args.imgsz, args.hit_radius)
    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()

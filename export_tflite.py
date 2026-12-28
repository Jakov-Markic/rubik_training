"""Export a trained checkpoint to the TFLite file the Flutter app loads, plus its contract.

Ultralytics' TFLite exporter needs Linux x86 or macOS (it fails on Windows), so run
this on Colab (see colab_export_tflite.py) or WSL:

  python export_tflite.py --weights best.pt                      # float32 (what ships today)
  python export_tflite.py --weights best.pt --precision w8a32    # INT8 weights, ~1/4 the size
  python export_tflite.py --weights best.pt --eval-data ../shared_datasets/pose_dataset_combined_cvat_8pt

Writes into --out-dir (default: exported/):
  cube_pose_8pt.tflite   -> solve_my_cube/assets/models/cube_pose_8pt.tflite
  model_contract.json    -> solve_my_cube/assets/models/model_contract.json

model_contract.json records which run the file came from and the exact input/output
layout, so the app (and anyone debugging it) can tell which model is shipped.

Needs Ultralytics >= 8.4.83, where TFLite export became LiteRT export and precision is
chosen with ``quantize``. LiteRT export has no FP16 option any more (``half=True`` is
refused), so the size options are float32, w8a32 (dynamic-range INT8 weights, float
activations, no calibration) and int8 (full INT8, calibrated on --calib-data). Always
compare the sticker-hit numbers (--eval-data) against float32 before shipping a
quantised file, and check it on the phone's GPU delegate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from cube_geometry import FLIP_IDX, NUM_KEYPOINTS

CONTRACT_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=320, help="Must match RubikDetector.inputSize in the app.")
    parser.add_argument("--precision", choices=["fp32", "w8a32", "int8"], default="fp32")
    parser.add_argument("--calib-data", type=Path, default=None, help="data.yaml for --precision int8 calibration.")
    parser.add_argument("--out-dir", type=Path, default=Path("exported"))
    parser.add_argument(
        "--eval-data",
        type=Path,
        default=None,
        help=(
            "YOLO pose dataset root. If set, the exported file is scored with "
            "evaluate_sticker_hits.py and the result goes into the contract."
        ),
    )
    parser.add_argument("--eval-split", default="val")
    parser.add_argument(
        "--convention",
        choices=["auto", "canonical-v1", "legacy"],
        default="auto",
        help=(
            "Keypoint order the model was trained on. auto: 'legacy' when the run's args.yaml "
            "has fliplr 0 (runs up to v7, hand-labelled order), else 'canonical-v1'."
        ),
    )
    parser.add_argument("--run-name", default=None, help="Run name for the contract (default: the run folder's name).")
    return parser.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tflite_input_shape(path: Path) -> list[int] | None:
    """Input tensor shape as stored in the file (NHWC for Ultralytics exports)."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tensorflow.lite.python.interpreter import Interpreter
        except ImportError:
            return None
    interpreter = Interpreter(model_path=str(path))
    return [int(v) for v in interpreter.get_input_details()[0]["shape"]]


def run_info(weights: Path, run_name: str | None) -> dict:
    """Run name, data and training settings, read from the run folder next to the weights."""
    run_dir = weights.resolve().parent.parent
    info: dict = {"run_name": run_name or run_dir.name, "weights": weights.name, "weights_sha256": sha256(weights)}
    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        import yaml

        a = yaml.safe_load(args_yaml.read_text(encoding="utf-8")) or {}
        info["train_args"] = {k: a.get(k) for k in ("data", "imgsz", "epochs", "model", "fliplr", "degrees", "scale") if k in a}
    for name in ("sticker_report_val.json", "sticker_report_test.json"):
        report = run_dir / name
        if report.exists():
            info[name.removesuffix(".json")] = json.loads(report.read_text(encoding="utf-8"))["overall"]
    return info


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    quantize = {"fp32": 32, "w8a32": "w8a32", "int8": 8}[args.precision]
    extra = {}
    if args.precision == "int8":
        if args.calib_data is None:
            raise SystemExit("--precision int8 needs --calib-data <data.yaml> for calibration images")
        extra["data"] = str(args.calib_data)
    exported = Path(model.export(format="litert", imgsz=args.imgsz, nms=False, quantize=quantize, **extra))
    if exported.is_dir():  # some versions return the output folder
        exported = next(p for p in sorted(exported.glob("*.tflite")))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_model = args.out_dir / "cube_pose_8pt.tflite"
    shutil.copy2(exported, out_model)

    run = run_info(args.weights, args.run_name)
    convention = args.convention
    if convention == "auto":
        fliplr = run.get("train_args", {}).get("fliplr")
        convention = "legacy" if fliplr in (0, 0.0) else "canonical-v1"

    contract = {
        "contract_version": CONTRACT_VERSION,
        "model_file": out_model.name,
        "model_sha256": sha256(out_model),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "precision": args.precision,
        "input": {
            "size": args.imgsz,
            "shape": tflite_input_shape(out_model),
            "color": "RGB",
            "range": [0.0, 1.0],
            "letterbox": {"fill": 114, "align": "center", "upscale": False},
        },
        "output": {
            "shape": [1, 5 + 3 * NUM_KEYPOINTS, "anchors"],
            "channels": "cx, cy, w, h, conf, then (x, y, visibility) for kp0..kp7",
            "coordinates": "normalized to the model input [0, 1]",
            "decode": "take the anchor with the highest conf; no NMS",
        },
        "keypoints": {
            "count": NUM_KEYPOINTS,
            "convention": convention,
            "description": (
                "kp0-3 front face clockwise in the image; front = largest camera-facing face; "
                "kp0 = left end of the front face's top edge; kp(i+4) = back corner behind kp(i). "
                "See rubik_training/cube_geometry.py."
                if convention == "canonical-v1"
                else "kp0-3 front face clockwise, kp0 roughly top-left, as hand-labelled (not enforced)."
            ),
            "flip_idx": FLIP_IDX if convention == "canonical-v1" else None,
        },
        "run": run,
    }

    if args.eval_data is not None:
        from evaluate_sticker_hits import evaluate, print_report

        report = evaluate(out_model, args.eval_data, args.eval_split, args.imgsz)
        print_report(report)
        contract["exported_eval"] = {"split": args.eval_split, **report["overall"]}

    contract_path = args.out_dir / "model_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    size_mb = out_model.stat().st_size / 1e6
    print(f"\nWrote {out_model} ({size_mb:.1f} MB, {args.precision}) and {contract_path}")
    print("Copy both into solve_my_cube/assets/models/.")


if __name__ == "__main__":
    main()

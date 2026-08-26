from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a labeling-ready set of frames from one or more short videos of "
            "the cube (record while slowly rotating/moving it through many angles, "
            "backgrounds, and distances). Samples at a target rate and drops blurry "
            "frames, so you don't waste CVAT labeling effort on near-duplicate or "
            "motion-blurred frames."
        )
    )
    parser.add_argument(
        "--video",
        action="append",
        required=True,
        help="Path to a video file. Repeat --video for multiple clips in one run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "video_frames",
        help="Where extracted JPEGs are written.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Target sampling rate in frames per second (default: 2.0 - one frame every half second).",
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=60.0,
        help=(
            "Minimum variance-of-Laplacian sharpness to keep a frame (default: 60.0). "
            "Lower this if too many frames get rejected as blurry; raise it if kept "
            "frames still look soft."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on saved frames per video (evenly subsampled if exceeded).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=90,
        help="JPEG quality for saved frames (default: 90).",
    )
    parser.add_argument(
        "--resize-long-side",
        type=int,
        default=1280,
        help=(
            "Downscale saved frames so their long side is at most this many pixels "
            "(default: 1280; pass 0 to keep original resolution). Training downscales to "
            "640px (mobile export to 320px) regardless, so keeping full camera resolution "
            "(e.g. 1920x1080+) just makes CVAT uploads/labeling slower for no benefit."
        ),
    )
    return parser.parse_args()


def _blur_score(frame_bgr) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def _resize_long_side(frame, long_side: int):
    h, w = frame.shape[:2]
    current_long = max(h, w)
    if long_side <= 0 or current_long <= long_side:
        return frame
    scale = long_side / current_long
    return cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def extract_from_video(
    video_path: Path,
    output_dir: Path,
    target_fps: float,
    blur_threshold: float,
    max_frames: int | None,
    jpeg_quality: int,
    resize_long_side: int,
) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source_fps / target_fps))

    stem = video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    scanned = 0
    saved = 0
    skipped_blurry = 0
    candidates: list[tuple[int, "cv2.typing.MatLike"]] = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            scanned += 1
            score = _blur_score(frame)
            if score < blur_threshold:
                skipped_blurry += 1
            else:
                candidates.append((frame_idx, frame))
        frame_idx += 1
    cap.release()

    if max_frames is not None and len(candidates) > max_frames:
        # Evenly subsample across the kept (sharp) candidates rather than
        # just taking the first N, to preserve angle/pose diversity.
        indices = [round(i * (len(candidates) - 1) / (max_frames - 1)) for i in range(max_frames)]
        candidates = [candidates[i] for i in sorted(set(indices))]

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    for frame_idx, frame in candidates:
        out_path = output_dir / f"{stem}_{frame_idx:06d}.jpg"
        frame = _resize_long_side(frame, resize_long_side)
        cv2.imwrite(str(out_path), frame, encode_params)
        saved += 1

    return scanned, saved, skipped_blurry


def main() -> None:
    args = parse_args()
    total_scanned = 0
    total_saved = 0
    total_blurry = 0

    for video_str in args.video:
        video_path = Path(video_str)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        scanned, saved, skipped_blurry = extract_from_video(
            video_path,
            args.output_dir,
            args.fps,
            args.blur_threshold,
            args.max_frames,
            args.jpeg_quality,
            args.resize_long_side,
        )
        print(f"{video_path.name}: scanned {scanned}, saved {saved}, skipped (blurry) {skipped_blurry}")
        total_scanned += scanned
        total_saved += saved
        total_blurry += skipped_blurry

    print(f"\nTotal: scanned {total_scanned}, saved {total_saved} frames to {args.output_dir}, skipped {total_blurry} blurry")
    print("Next: import that folder into CVAT (see README_TRAINING.md) and label the 8 corners.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

FRAME_INDEX_RE = re.compile(r"^(.*)_(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Thin out near-duplicate frames from extract_video_frames.py output. Frames "
            "are grouped by source-video prefix (the 'clip1' in clip1_000042.jpg) and "
            "processed in frame-index order; each candidate is compared to the last KEPT "
            "frame in its group (not just the previous raw frame), so slow motion still "
            "accumulates into new keeps once enough has actually changed - a cube sitting "
            "still for 2 seconds collapses to ~1 kept frame instead of a dozen near-copies."
        )
    )
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent / "video_frames")
    parser.add_argument(
        "--min-diff",
        type=float,
        default=12.0,
        help=(
            "Minimum mean-absolute-difference (0-255 scale, on a downsampled grayscale "
            "compare) versus the last kept frame to keep a new frame (default: 12.0). "
            "Lower = keeps more/closer frames; higher = thins more aggressively."
        ),
    )
    parser.add_argument(
        "--move-to",
        type=Path,
        default=None,
        help="Move near-duplicates here instead of deleting (default: <folder>/near_duplicates).",
    )
    parser.add_argument("--delete", action="store_true", help="Delete near-duplicates instead of moving them.")
    parser.add_argument("--dry-run", action="store_true", help="Only report what would happen; don't move/delete anything.")
    return parser.parse_args()


def _compare_key(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _group_key(path: Path) -> tuple[str, int]:
    m = FRAME_INDEX_RE.match(path.stem)
    if m:
        return m.group(1), int(m.group(2))
    return path.stem, 0


def main() -> None:
    args = parse_args()
    files = sorted(args.folder.glob("*.jpg"), key=_group_key)
    if not files:
        print(f"No .jpg files found in {args.folder}")
        return

    groups: dict[str, list[Path]] = {}
    for f in files:
        prefix, _idx = _group_key(f)
        groups.setdefault(prefix, []).append(f)

    move_to = args.move_to or (args.folder / "near_duplicates")
    total_kept = 0
    total_removed = 0

    for prefix, group_files in groups.items():
        kept_key: np.ndarray | None = None
        kept = 0
        removed = 0
        for f in group_files:
            key = _compare_key(f)
            if kept_key is None:
                kept_key = key
                kept += 1
                continue
            diff = float(np.abs(key - kept_key).mean())
            if diff < args.min_diff:
                removed += 1
                if not args.dry_run:
                    if args.delete:
                        f.unlink()
                    else:
                        move_to.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(f), str(move_to / f.name))
            else:
                kept_key = key
                kept += 1
        print(f"{prefix}: {len(group_files)} frames -> keep {kept}, remove {removed}")
        total_kept += kept
        total_removed += removed

    action = "Would remove" if args.dry_run else ("Deleted" if args.delete else f"Moved to {move_to}")
    print(f"\nTotal: keep {total_kept}, {action.lower() if args.dry_run else action} {total_removed}")


if __name__ == "__main__":
    main()

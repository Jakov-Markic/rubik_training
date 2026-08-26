from __future__ import annotations

from pathlib import Path
from statistics import median

ROOT = Path(r"c:\Users\User\Desktop\SolveMeCube\rubik_training\detect_dataset_final\pseudo_labels\labels\train")


def parse_label(path: Path) -> list[float]:
    parts = path.read_text(encoding="utf-8").strip().split()
    return [float(x) for x in parts]


def main() -> None:
    files = sorted(ROOT.glob("real_cube_*.txt"))
    if not files:
        print("No label files found")
        return

    areas = []
    rows = []
    for p in files:
        vals = parse_label(p)
        if len(vals) < 29:
            rows.append((p.name, "short", 0.0))
            continue

        cx, cy, w, h = vals[1], vals[2], vals[3], vals[4]
        area = w * h
        areas.append(area)

        left = cx - w / 2.0
        right = cx + w / 2.0
        top = cy - h / 2.0
        bottom = cy + h / 2.0

        outside = 0
        visible = 0
        for i in range(8):
            x = vals[5 + i * 3]
            y = vals[5 + i * 3 + 1]
            v = int(vals[5 + i * 3 + 2])
            if v > 0:
                visible += 1
                if x < left - 0.03 or x > right + 0.03 or y < top - 0.03 or y > bottom + 0.03:
                    outside += 1

        rows.append((p.name, visible, area, outside, w, h))

    med_area = median(areas) if areas else 0.0

    flagged = []
    for r in rows:
        if len(r) == 3:
            flagged.append((r[0], "short"))
            continue

        name, visible, area, outside, w, h = r
        reasons = []
        if visible < 6:
            reasons.append(f"visible={visible}")
        if outside >= 2:
            reasons.append(f"outside={outside}")
        if med_area > 0 and area < med_area * 0.55:
            reasons.append(f"small_bbox={area:.4f}")
        if med_area > 0 and area > med_area * 1.75:
            reasons.append(f"large_bbox={area:.4f}")
        if w < 0.05 or h < 0.05:
            reasons.append(f"tiny_wh={w:.3f}x{h:.3f}")

        if reasons:
            flagged.append((name, ", ".join(reasons)))

    print(f"total={len(files)}")
    print(f"flagged={len(flagged)}")
    for name, reason in flagged:
        print(f"{name}: {reason}")


if __name__ == "__main__":
    main()

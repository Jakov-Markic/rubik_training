from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coco_keypoints_to_yolo_pose import assign_groups, split_by_group  # noqa: E402


def test_groups_by_clip_session_and_window():
    names = [
        "extra1__vid1_000015.jpg",
        "extra1__vid1_000030.jpg",
        "extra1__vid2_000015.jpg",
        "real_cube__real_cube_000003.jpg",
        "real_cube__real_cube_000012.jpg",
        "real_life__20260809_144516.jpg",
        "real_life__20260809_144540.jpg",
        "real_life__20260809_145000.jpg",
    ]
    g = assign_groups(names, {"real_cube": 10}, session_gap_s=30)
    assert g["extra1__vid1_000015.jpg"] == g["extra1__vid1_000030.jpg"] == "extra1/vid1"
    assert g["extra1__vid2_000015.jpg"] == "extra1/vid2"
    assert g["real_cube__real_cube_000003.jpg"] == "real_cube/real_cube#0"
    assert g["real_cube__real_cube_000012.jpg"] == "real_cube/real_cube#1"
    assert g["real_life__20260809_144516.jpg"] == g["real_life__20260809_144540.jpg"]
    assert g["real_life__20260809_145000.jpg"] != g["real_life__20260809_144516.jpg"]


def test_split_never_cuts_a_group_and_honours_test_groups():
    names = [f"extra1__vid{c}_{i:06d}.jpg" for c in range(1, 11) for i in range(0, 300, 15)]
    groups = assign_groups(names, {}, 30)
    split = split_by_group(names, groups, 0.9, 42, [r"vid10$"])
    by_group: dict[str, set[str]] = {}
    for n in names:
        by_group.setdefault(groups[n], set()).add(split[n])
    assert all(len(s) == 1 for s in by_group.values())
    assert by_group["extra1/vid10"] == {"test"}
    assert sum(s == {"val"} for s in by_group.values()) >= 1
    assert sum(s == {"train"} for s in by_group.values()) >= 7


def _coco(tmp: Path) -> Path:
    (tmp / "imgs").mkdir()
    images, anns = [], []
    for i, name in enumerate(["a__clipA_000001.jpg", "a__clipB_000001.jpg"], start=1):
        (tmp / "imgs" / name).write_bytes(b"x")
        images.append({"id": i, "file_name": name, "width": 100, "height": 100})
    # Image 1: two cubes, one with a corner far outside the frame, given in a
    # rotated corner order (front face starts at the bottom-right corner).
    front = [(60, 60), (20, 60), (20, 20), (60, 20)]
    back = [(70, 70), (30, 70), (30, 30), (70, 30)]
    kps = [v for x, y in front + back for v in (x, y, 2)]
    anns.append({"id": 1, "image_id": 1, "category_id": 2, "bbox": [20, 20, 50, 50], "keypoints": kps})
    out = list(kps)
    out[0] = -40
    anns.append({"id": 2, "image_id": 1, "category_id": 2, "bbox": [0, 20, 70, 50], "keypoints": out})
    anns.append({"id": 3, "image_id": 2, "category_id": 2, "bbox": [20, 20, 50, 50], "keypoints": kps})
    anns.append({"id": 4, "image_id": 2, "category_id": 2, "bbox": [20, 20, 50, 50], "keypoints": kps[:12]})
    path = tmp / "coco.json"
    path.write_text(json.dumps({"images": images, "annotations": anns, "categories": [{"id": 2, "name": "cube_corners"}]}))
    return path


def test_converter_end_to_end(tmp_path):
    coco = _coco(tmp_path)
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "coco_keypoints_to_yolo_pose.py"), "--coco-json", str(coco),
           "--images-root", str(tmp_path / "imgs"), "--output-root", str(out), "--train-ratio", "0.5"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "keypoints_outside_image: 1" in res.stdout
    assert "skipped_short_keypoints: 1" in res.stdout
    assert "flip_idx: [1, 0, 3, 2, 5, 4, 7, 6]" in (out / "data.yaml").read_text()

    labels = list(out.glob("labels/*/a__clipA_000001.txt"))
    assert len(labels) == 1
    lines = labels[0].read_text().splitlines()
    assert len(lines) == 2, "both cubes of one image must be kept"
    first = [float(v) for v in lines[0].split()]
    # Canonical order starts at the top-left corner (20, 20) and runs clockwise.
    assert first[5:7] == [0.2, 0.2]
    assert first[8:10] == [0.6, 0.2]
    for line in lines:
        vals = [float(v) for v in line.split()]
        assert min(vals) >= 0 and max(vals[1:]) <= 2  # visibility <= 2, coords in [0, 1]

    split = json.loads((out / "split.json").read_text())
    assert set(split["images"]) == {"a__clipA_000001.jpg", "a__clipB_000001.jpg"}

    # --split-from reproduces the same assignment.
    out2 = tmp_path / "out2"
    cmd2 = [str(out2) if c == str(out) else c for c in cmd] + ["--split-from", str(out / "split.json")]
    subprocess.run(cmd2, capture_output=True, text=True, check=True)
    split2 = json.loads((out2 / "split.json").read_text())
    assert {k: v["split"] for k, v in split2["images"].items()} == {k: v["split"] for k, v in split["images"].items()}

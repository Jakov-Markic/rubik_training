from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retarget COCO keypoints category name for CVAT import")
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--category-name", type=str, default="cube_corners")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = args.input_json.resolve()
    dst = args.output_json.resolve()

    data = json.loads(src.read_text(encoding="utf-8"))
    categories = data.get("categories", [])
    if not categories:
        raise ValueError("No categories found in COCO JSON")

    # Keep ids and keypoint order intact; only retarget label name to match CVAT skeleton label.
    categories[0]["name"] = args.category_name
    categories[0]["supercategory"] = "object"

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote: {dst}")
    print(f"Category: {categories[0].get('name')}")
    print(f"Keypoints: {categories[0].get('keypoints')}")


if __name__ == "__main__":
    main()

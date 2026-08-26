from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge multiple CVAT COCO keypoints exports into one dataset with copied images."
    )
    parser.add_argument(
        "--input-json",
        action="append",
        required=True,
        help="Path to a COCO keypoints JSON (repeat for each dataset).",
    )
    parser.add_argument(
        "--images-root",
        action="append",
        required=True,
        help="Path to image root corresponding to each --input-json (same order).",
    )
    parser.add_argument(
        "--dataset-tag",
        action="append",
        default=None,
        help="Optional tag for each dataset used to avoid filename collisions (same order).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output root. Writes images/all and annotations/merged_keypoints.json",
    )
    parser.add_argument("--cube-label", default="cube")
    parser.add_argument("--keypoint-label", default="cube_corners")
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _cat_name_by_id(coco: dict) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for c in coco.get("categories", []):
        mapping[int(c["id"])] = str(c.get("name", ""))
    return mapping


def _resolve_image(images_root: Path, file_name: str) -> Path:
    direct = images_root / file_name
    if direct.exists():
        return direct

    basename = Path(file_name).name
    flat = images_root / basename
    if flat.exists():
        return flat

    matches = list(images_root.rglob(basename))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(f"Multiple candidates found for {file_name} under {images_root}")
    raise FileNotFoundError(f"Could not resolve image {file_name} under {images_root}")


def main() -> None:
    args = parse_args()

    input_jsons = [Path(p).resolve() for p in args.input_json]
    images_roots = [Path(p).resolve() for p in args.images_root]
    if len(input_jsons) != len(images_roots):
        raise ValueError("--input-json and --images-root counts must match")

    if args.dataset_tag is None or len(args.dataset_tag) == 0:
        tags = [f"ds{i+1}" for i in range(len(input_jsons))]
    else:
        if len(args.dataset_tag) != len(input_jsons):
            raise ValueError("--dataset-tag count must match --input-json count when provided")
        tags = args.dataset_tag

    out_root = args.output_root.resolve()
    out_images = out_root / "images" / "all"
    out_ann = out_root / "annotations"
    # Clear first: merged_keypoints.json always fully reflects the current inputs, but
    # images/all/ previously kept every earlier run's copied files too (orphaned once a
    # source/tag is dropped) -- harmless for training here since it reads the JSON, not
    # the directory, but wastes disk and confuses anyone browsing the folder.
    shutil.rmtree(out_images, ignore_errors=True)
    out_images.mkdir(parents=True, exist_ok=True)
    out_ann.mkdir(parents=True, exist_ok=True)

    merged_images: list[dict] = []
    merged_annotations: list[dict] = []

    next_image_id = 1
    next_ann_id = 1

    categories = [
        {"id": 1, "name": args.cube_label, "supercategory": "object", "keypoints": [], "skeleton": []},
        {
            "id": 2,
            "name": args.keypoint_label,
            "supercategory": "object",
            "keypoints": ["kp0", "kp1", "kp2", "kp3", "kp4", "kp5", "kp6", "kp7"],
            "skeleton": [[1, 2], [2, 3], [3, 4], [4, 1], [5, 6], [6, 7], [7, 8], [8, 5], [1, 5], [2, 6], [3, 7], [4, 8]],
        },
    ]

    for idx, (json_path, img_root, tag) in enumerate(zip(input_jsons, images_roots, tags), start=1):
        coco = _load_json(json_path)
        cat_by_id = _cat_name_by_id(coco)
        images_by_id = {int(im["id"]): im for im in coco.get("images", [])}

        kept_category_ids = {
            cid for cid, name in cat_by_id.items() if name in {args.cube_label, args.keypoint_label}
        }

        anns_by_image: dict[int, list[dict]] = {}
        for ann in coco.get("annotations", []):
            cid = int(ann.get("category_id", -1))
            if cid not in kept_category_ids:
                continue
            img_id = int(ann["image_id"])
            anns_by_image.setdefault(img_id, []).append(ann)

        for src_image_id, image_info in images_by_id.items():
            if src_image_id not in anns_by_image:
                continue

            src_name = str(image_info["file_name"])
            src_path = _resolve_image(img_root, src_name)
            dst_name = f"{tag}__{Path(src_name).name}"
            dst_path = out_images / dst_name
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)

            merged_images.append(
                {
                    "id": next_image_id,
                    "file_name": dst_name,
                    "width": int(image_info.get("width", 0)),
                    "height": int(image_info.get("height", 0)),
                    "license": 0,
                    "flickr_url": "",
                    "coco_url": "",
                    "date_captured": 0,
                }
            )

            for ann in anns_by_image[src_image_id]:
                ann_name = cat_by_id[int(ann["category_id"])]
                new_cat_id = 1 if ann_name == args.cube_label else 2

                new_ann = {
                    "id": next_ann_id,
                    "image_id": next_image_id,
                    "category_id": new_cat_id,
                    "bbox": ann.get("bbox", [0, 0, 0, 0]),
                    "area": float(ann.get("area", 0)),
                    "iscrowd": int(ann.get("iscrowd", 0)),
                }
                if "keypoints" in ann:
                    new_ann["keypoints"] = ann["keypoints"]
                if "num_keypoints" in ann:
                    new_ann["num_keypoints"] = int(ann.get("num_keypoints", 0))

                merged_annotations.append(new_ann)
                next_ann_id += 1

            next_image_id += 1

        print(f"[{idx}/{len(input_jsons)}] merged {json_path.name} with tag '{tag}'")

    merged = {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {"description": "Merged CVAT COCO keypoints dataset", "version": "1.0"},
        "categories": categories,
        "images": merged_images,
        "annotations": merged_annotations,
    }

    out_json = out_ann / "merged_keypoints.json"
    out_json.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote merged COCO: {out_json}")
    print(f"Images: {len(merged_images)}")
    print(f"Annotations: {len(merged_annotations)}")


if __name__ == "__main__":
    main()

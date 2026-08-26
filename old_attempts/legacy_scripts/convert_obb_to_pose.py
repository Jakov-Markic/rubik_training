"""
Convert existing OBB / sticker annotations into a YOLO pose (keypoints) dataset.
- Reads quadrilateral sticker annotations from `obb_dataset/labels/(train|val)`.
- Falls back to detecting a cube contour if a label file is missing (from `rubiks_cube_data`).
- Clusters sticker corner points into up to 8 cube corner keypoints (x,y,v).
- Writes YOLO pose-style labels into `pose_dataset/labels/(train|val)` and copies images to `pose_dataset/images/(train|val)`.
- Writes `pose_dataset/data.yaml` with `kpt_shape: [8,3]` so Ultralytics pose trainer can use it.

Notes:
- This is a heuristic converter. Inspect `pose_dataset/labels` for quality before long training.
"""

from pathlib import Path
import argparse
import random
import shutil
import cv2
import numpy as np


def read_obb_label(label_path):
    """Return list of polygon points (in normalized coords) from an OBB label file."""
    pts = []
    try:
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 9:
                    # category + 8 coords
                    nums = list(map(float, parts[1:9]))
                    # group into 4 (x,y)
                    for i in range(0, 8, 2):
                        pts.append((nums[i], nums[i+1]))
    except FileNotFoundError:
        return []
    return pts


def detect_cube_contour_points(image):
    """Return 4 contour corner points in normalized coords as fallback."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # fallback to entire image corners
        return [(0,0),(1,0),(1,1),(0,1)]
    contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)  # float coords
    # normalize
    norm = [(float(x)/w, float(y)/h) for x, y in box]
    return norm


def cluster_points(points_px, max_k=8, thresh=None):
    """Simple online clustering: group points within `thresh` pixels.
    Returns up to max_k cluster centers. If fewer clusters found, returns fewer.
    """
    if not points_px:
        return []
    pts = [np.array(p, dtype=float) for p in points_px]
    if thresh is None:
        # heuristic
        all_coords = np.vstack(pts)
        diag = np.linalg.norm(all_coords.max(axis=0) - all_coords.min(axis=0))
        thresh = max(10.0, diag * 0.03)
    clusters = []  # list of (sum, count)
    centers = []
    for p in pts:
        assigned = False
        for i, c in enumerate(centers):
            if np.linalg.norm(p - c) <= thresh:
                # update center
                s, cnt = clusters[i]
                s += p
                cnt += 1
                clusters[i] = (s, cnt)
                centers[i] = clusters[i][0] / clusters[i][1]
                assigned = True
                break
        if not assigned:
            clusters.append((p.copy(), 1))
            centers.append(p.copy())
    # sort clusters by size descending
    sizes = [c[1] for c in clusters]
    idx = sorted(range(len(clusters)), key=lambda i: sizes[i], reverse=True)
    centers_sorted = [centers[i] for i in idx]
    # return up to max_k
    return centers_sorted[:max_k]


def process_image(img_path, obb_label_paths):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]
    # collect normalized polygon points from any matching obb label file(s)
    norm_pts = []
    for lp in obb_label_paths:
        norm_pts.extend(read_obb_label(lp))
    if not norm_pts:
        # fallback to contour detection
        cnt = detect_cube_contour_points(img)
        norm_pts = cnt
    # convert to pixel coords
    pts_px = [(x * w, y * h) for x, y in norm_pts]
    centers = cluster_points(pts_px, max_k=8, thresh=min(w,h)*0.04)
    # convert centers back to normalized coords
    kpts = []
    for c in centers:
        kpts.append((float(c[0]/w), float(c[1]/h), 1))
    # pad up to 8 with invisible keypoints
    while len(kpts) < 8:
        kpts.append((0.0, 0.0, 0))
    # compute bbox around visible keypoints
    vis = [ (x,y) for x,y,v in kpts if v>0 ]
    if vis:
        xs = [x for x,y in vis]
        ys = [y for x,y in vis]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
    else:
        minx, miny, maxx, maxy = 0.0, 0.0, 1.0, 1.0
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    bw = max(1e-6, (maxx - minx))
    bh = max(1e-6, (maxy - miny))
    return img, (cx, cy, bw, bh), kpts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--obb-root', default='obb_dataset', help='Existing OBB dataset root')
    p.add_argument('--rubiks-root', default='rubiks_cube_data/training/training/images', help='Additional images folder (optional)')
    p.add_argument('--out', default='pose_dataset', help='Output pose dataset root')
    p.add_argument('--train-frac', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    obb_root = Path(args.obb_root)
    rubiks_root = Path(args.rubiks_root)
    out_root = Path(args.out)

    # gather candidate images
    obb_images = list((obb_root / 'images').rglob('*.jpg'))
    extra_images = list(rubiks_root.rglob('*.jpg')) if rubiks_root.exists() else []
    all_images = sorted(set(obb_images + extra_images))
    if not all_images:
        raise RuntimeError('No images found in obb_dataset or rubiks_cube_data')

    random.Random(args.seed).shuffle(all_images)
    split = int(len(all_images) * args.train_frac)
    train_imgs = all_images[:split]
    val_imgs = all_images[split:]

    # prepare output dirs
    for sub in ['train', 'val']:
        (out_root / 'images' / sub).mkdir(parents=True, exist_ok=True)
        (out_root / 'labels' / sub).mkdir(parents=True, exist_ok=True)

    def find_label_paths(img_path):
        # look in obb_dataset labels train/val for a matching stem
        stems = [img_path.stem]
        label_paths = []
        for sub in ['train', 'val']:
            candidate = obb_root / 'labels' / sub / (img_path.stem + '.txt')
            if candidate.exists():
                label_paths.append(candidate)
        return label_paths

    def write_label(out_label_path, bbox, kpts):
        # YOLO pose label format: class cx cy w h kx1 ky1 v1 kx2 ky2 v2 ...
        vals = [0, bbox[0], bbox[1], bbox[2], bbox[3]]
        for x,y,v in kpts:
            vals.extend([x, y, int(v)])
        with open(out_label_path, 'w') as f:
            f.write(' '.join(str(x) for x in vals) + '\n')

    # process splits
    for split_name, imgs in [('train', train_imgs), ('val', val_imgs)]:
        print(f'Processing {len(imgs)} images for {split_name}')
        for img_path in imgs:
            label_paths = find_label_paths(img_path)
            try:
                img, bbox, kpts = process_image(img_path, label_paths)
            except Exception as e:
                print('  Skipping', img_path, 'error', e)
                continue
            # copy image
            dst_img = out_root / 'images' / split_name / img_path.name
            shutil.copy2(img_path, dst_img)
            # write label
            dst_lbl = out_root / 'labels' / split_name / (img_path.stem + '.txt')
            write_label(dst_lbl, bbox, kpts)

    # write data.yaml
    yaml = {
        'path': str(out_root.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,
        'names': ['cube'],
        'kpt_shape': [8, 3],
    }
    import yaml as _yaml
    with open(out_root / 'data.yaml', 'w') as f:
        _yaml.dump(yaml, f)
    print('Wrote pose dataset to', out_root)


if __name__ == '__main__':
    main()

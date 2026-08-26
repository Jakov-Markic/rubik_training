import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
JSON_PATH = ROOT / 'real_keypoints' / 'annotations' / 'person_keypoints_default.json'
IMAGE_ROOT = ROOT / 'homemade_dataset'
OUT_DIR = ROOT / 'real_keypoints' / 'preview'

COLORS = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 140, 0),
    (0, 140, 255),
]


def main() -> None:
    if not JSON_PATH.exists():
        raise FileNotFoundError(JSON_PATH)
    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(IMAGE_ROOT)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(JSON_PATH.read_text(encoding='utf-8'))
    images = {img['id']: img for img in data['images']}
    anns = data['annotations']

    count = 0
    for ann in anns[:6]:
        image_id = ann['image_id']
        info = images[image_id]
        name = info['file_name']
        img_path = IMAGE_ROOT / name
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        pts = ann['keypoints']
        for i in range(0, len(pts), 3):
            x, y, v = pts[i], pts[i + 1], pts[i + 2]
            if v <= 0:
                continue
            cv2.circle(image, (int(round(x)), int(round(y))), 16, COLORS[i // 3 % len(COLORS)], 3)
            cv2.putText(
                image,
                str(i // 3),
                (int(round(x)) + 10, int(round(y)) + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        save_path = OUT_DIR / f'preview_{Path(name).stem}.png'
        ok = cv2.imwrite(str(save_path), image)
        if ok:
            print(f'Wrote {save_path}')
            count += 1

    print(f'Created {count} preview images in {OUT_DIR}')


if __name__ == '__main__':
    main()

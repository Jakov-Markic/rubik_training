import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JSON_PATH = ROOT / 'real_keypoints' / 'annotations' / 'person_keypoints_default.json'


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding='utf-8'))
    images = {img['id']: img for img in data['images']}
    anns = data['annotations']

    visible_counts = []
    outside = 0
    low_vis = 0
    for ann in anns:
        image_info = images[ann['image_id']]
        w = float(image_info['width'])
        h = float(image_info['height'])
        pts = ann['keypoints']
        vis = 0
        for i in range(0, len(pts), 3):
            x, y, v = pts[i], pts[i + 1], pts[i + 2]
            if v > 0:
                vis += 1
            if x < 0 or y < 0 or x > w or y > h:
                outside += 1
        visible_counts.append(vis)
        if vis < 4:
            low_vis += 1

    print(f'annotations: {len(anns)}')
    print(f'images: {len(images)}')
    print(f'min visible points: {min(visible_counts)}')
    print(f'max visible points: {max(visible_counts)}')
    print(f'avg visible points: {sum(visible_counts) / len(visible_counts):.2f}')
    print(f'annotations with fewer than 4 visible points: {low_vis}')
    print(f'points outside image bounds: {outside}')

    for sample in anns[:3]:
        image_info = images[sample['image_id']]
        print('sample image:', image_info['file_name'])
        pts = sample['keypoints']
        for i in range(0, len(pts), 3):
            x, y, v = pts[i], pts[i + 1], pts[i + 2]
            print(f'  kp{i//3}: ({x:.1f}, {y:.1f}) v={v}')


if __name__ == '__main__':
    main()

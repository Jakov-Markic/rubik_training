import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import glob


def draw_polygons(img, polys, color=(0,255,0), thickness=2):
    for pts in polys:
        pts = np.array(pts, dtype=np.int32).reshape(-1,2)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)
        for (x,y) in pts:
            cv2.circle(img, (int(x),int(y)), 4, (0,0,255), -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='runs/obb/rubiks_smoke_smoke/weights/last.pt')
    p.add_argument('--image', required=False, help='Path to input image; if omitted or not found a dataset sample will be used')
    p.add_argument('--out', default='out.jpg')
    p.add_argument('--device', default='cpu')
    p.add_argument('--imgsz', type=int, default=640)
    args = p.parse_args()

    model = YOLO(args.weights)

    # Resolve input image: if none provided or path missing, pick a sample from dataset
    image_path = None
    if args.image:
        pth = Path(args.image)
        if pth.exists():
            image_path = pth
        else:
            print(f"Warning: provided image '{args.image}' not found.")

    if image_path is None:
        # Look for a validation sample in the OBB dataset
        candidates = list(Path('obb_dataset/images/val').glob('*.jpg'))
        if not candidates:
            # fallback to detect_dataset or any images folder
            candidates = list(Path('obb_dataset/images').rglob('*.jpg'))
        if not candidates:
            raise FileNotFoundError('No sample images found in obb_dataset/images to use for visualization. Provide --image explicitly.')
        image_path = candidates[0]
        print(f"Using sample image: {image_path}")

    results = model.predict(source=str(image_path), device=args.device, imgsz=args.imgsz, conf=0.25)

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(str(image_path))

    polys = []
    # results may be a list of Results objects
    for res in results:
        # Try oriented boxes (OBB) first
        obb = getattr(res, 'obb', None)
        if obb is None:
            # fallback: try boxes.xyxy (axis-aligned) or boxes.xywh
            boxes = getattr(res.boxes, 'xyxy', None)
            if boxes is not None and len(boxes):
                arr = boxes.cpu().numpy()
                for b in arr:
                    x1,y1,x2,y2 = b[:4]
                    polys.append([(x1,y1),(x2,y1),(x2,y2),(x1,y2)])
            continue

        # obb items may be tensors or nested; convert to numpy
        try:
            obb_arr = obb.cpu().numpy()
        except Exception:
            obb_arr = np.array(obb)

        h, w = img.shape[:2]
        for ob in obb_arr:
            pts = np.array(ob).reshape(4,2)
            # If normalized (values in 0..1), scale to image
            if pts.max() <= 1.01:
                pts[:,0] *= w
                pts[:,1] *= h
            polys.append(pts.flatten().tolist())

    draw_polygons(img, polys)
    cv2.imwrite(args.out, img)
    print(f'Wrote {args.out} (detected {len(polys)} quadrilaterals)')


if __name__ == '__main__':
    main()

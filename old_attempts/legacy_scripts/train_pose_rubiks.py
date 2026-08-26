from pathlib import Path
import argparse
import multiprocessing

try:
    import torch
    from ultralytics import YOLO
except ImportError as exc:
    raise RuntimeError('This script requires ultralytics and torch. Install with `python -m pip install ultralytics torch`') from exc


def parse_args():
    p = argparse.ArgumentParser(description='Train a YOLO pose model to predict cube corner keypoints.')
    p.add_argument('--data', default='pose_dataset/data.yaml', help='Path to pose dataset YAML produced by convert_obb_to_pose.py')
    p.add_argument('--weights', default='yolo26n-pose.pt', help='Pretrained pose weights (yolo26n-pose.pt recommended)')
    p.add_argument('--device', default=None, help='Device (e.g., 0 or cpu)')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--name', default='rubiks_last_run')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--verbose', action='store_true')
    return p.parse_args()


def main():
    multiprocessing.freeze_support()
    args = parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f'Dataset YAML not found: {data_yaml}. Run convert_obb_to_pose.py first.')

    weights = Path(args.weights)
    if not weights.exists():
        print(f'Warning: weights {weights} not found. Trainer will try to download or proceed with given string.')

    device = args.device if args.device is not None else ('0' if torch.cuda.is_available() else 'cpu')

    model = YOLO(str(weights))
    print('Starting pose training')
    print(f'  data: {data_yaml}')
    print(f'  weights: {weights}')
    print(f'  device: {device}')
    print(f'  epochs: {args.epochs}')
    print(f'  batch: {args.batch}')
    print(f'  imgsz: {args.imgsz}')
    print(f'  run name: {args.name}')

    results = model.train(
        data=str(data_yaml),
        task='pose',
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        name=args.name,
        workers=args.workers,
        resume=args.resume,
        verbose=args.verbose,
    )

    print('\nTraining complete.')
    try:
        best_path = getattr(results, 'best', None)
        if best_path:
            print(f'Best model saved at: {best_path}')
        elif hasattr(results, 'path'):
            print(f'Results path: {results.path}')
        else:
            print('Training results:')
            print(results)
    except Exception as e:
        print('Could not determine best model path:', e)
        print('Raw results object:', results)


if __name__ == '__main__':
    main()

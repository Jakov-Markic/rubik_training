from pathlib import Path
import argparse
import multiprocessing

try:
    import torch
    from ultralytics import YOLO
except ImportError as exc:
    raise RuntimeError('This script requires ultralytics and torch. Install with `python -m pip install ultralytics torch`') from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an oriented bounding box (OBB) sticker detection model on the existing Rubik cube dataset.'
    )
    parser.add_argument(
        '--data-yaml',
        default='obb_dataset/data.yaml',
        help='Path to the dataset YAML for OBB training.',
    )
    parser.add_argument(
        '--weights',
        default='yolov8n-obb.pt',
        help='Pretrained weights file for OBB training.',
    )
    parser.add_argument('--device', default=None, help='Device for training, e.g. 0, 0,1 or cpu.')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train.')
    parser.add_argument('--batch', type=int, default=8, help='Batch size for training.')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size for training.')
    parser.add_argument('--name', default='rubiks_cube_obb', help='Name of the training run.')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience.')
    parser.add_argument('--workers', type=int, default=0, help='Number of data loader workers.')
    parser.add_argument('--resume', action='store_true', help='Resume the last training run if available.')
    parser.add_argument('--verbose', action='store_true', help='Show training verbose output.')
    return parser.parse_args()


def main() -> None:
    multiprocessing.freeze_support()
    args = parse_args()

    data_path = Path(args.data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(f'Dataset YAML not found: {data_path}')

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f'Weight file not found: {weights_path}.\n'
            'Use a local YOLOv8 OBB checkpoint such as yolov8n-obb.pt or download one from ultralytics.'
        )

    device = args.device
    if device is None:
        device = '0' if torch.cuda.is_available() else 'cpu'

    model = YOLO(str(weights_path))
    print('Starting OBB training for Rubik cube sticker detection')
    print(f'  data: {data_path}')
    print(f'  weights: {weights_path}')
    print(f'  device: {device}')
    print(f'  epochs: {args.epochs}')
    print(f'  batch: {args.batch}')
    print(f'  img size: {args.imgsz}')
    print(f'  run name: {args.name}')

    results = model.train(
        data=str(data_path),
        task='obb',
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        name=args.name,
        patience=args.patience,
        pretrained=True,
        workers=args.workers,
        resume=args.resume,
        verbose=args.verbose,
    )

    print('\nTraining complete.')
    # Some Ultralytics trainers (e.g. OBB) return metrics objects without a
    # `best` attribute. Be defensive when printing the saved model path.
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

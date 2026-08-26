import argparse
import multiprocessing
import shutil
from pathlib import Path

try:
    import torch
    from torch.utils.mobile_optimizer import optimize_for_mobile
    from ultralytics import YOLO
except ImportError as exc:
    raise RuntimeError(
        'This script requires torch and ultralytics in rubik_training/venv.'
    ) from exc


ROOT = Path(__file__).resolve().parent
DETECT_DATASET = ROOT / 'detect_dataset'
OBB_DATASET = ROOT / 'obb_dataset'
HOMEMADE_DATASET = ROOT / 'homemade_labeled_dataset'
COMBINED_DATASET = ROOT / 'detect_dataset_final'
APP_MODELS_DIR = ROOT.parent / 'solve_my_cube' / 'assets' / 'models'

RUN_NAME = 'rubiks_cube_detector_final'
BASE_WEIGHTS = 'yolo26n.pt'
EPOCHS = 120
BATCH = 16
IMGSZ = 640
WORKERS = 0
PATIENCE = 20
DEVICE = '0' if torch.cuda.is_available() else 'cpu'


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _ensure_structure(root: Path) -> None:
    for split in ('train', 'val'):
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (root / 'labels' / split).mkdir(parents=True, exist_ok=True)


def _copy_detect_split(split: str) -> int:
    count = 0
    src_images = DETECT_DATASET / 'images' / split
    src_labels = DETECT_DATASET / 'labels' / split
    dst_images = COMBINED_DATASET / 'images' / split
    dst_labels = COMBINED_DATASET / 'labels' / split

    for image_path in sorted(src_images.glob('*.jpg')):
        label_path = src_labels / f'{image_path.stem}.txt'
        if not label_path.exists():
            continue

        dst_image = dst_images / f'synth_{image_path.name}'
        dst_label = dst_labels / f'synth_{label_path.name}'
        shutil.copy2(image_path, dst_image)
        shutil.copy2(label_path, dst_label)
        count += 1

    return count


def _obb_label_to_detect_line(label_path: Path) -> str | None:
    xs = []
    ys = []
    for raw_line in label_path.read_text().splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 9:
            continue
        coords = [float(v) for v in parts[1:9]]
        xs.extend(coords[0::2])
        ys.extend(coords[1::2])

    if not xs or not ys:
        return None

    min_x = max(0.0, min(xs))
    max_x = min(1.0, max(xs))
    min_y = max(0.0, min(ys))
    max_y = min(1.0, max(ys))

    width = max_x - min_x
    height = max_y - min_y
    if width <= 0.0 or height <= 0.0:
        return None

    cx = min_x + width / 2.0
    cy = min_y + height / 2.0
    return f'0 {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}\n'


def _copy_obb_split(split: str) -> int:
    count = 0
    src_images = OBB_DATASET / 'images' / split
    src_labels = OBB_DATASET / 'labels' / split
    dst_images = COMBINED_DATASET / 'images' / split
    dst_labels = COMBINED_DATASET / 'labels' / split

    for image_path in sorted(src_images.glob('*.jpg')):
        label_path = src_labels / f'{image_path.stem}.txt'
        if not label_path.exists():
            continue

        detect_line = _obb_label_to_detect_line(label_path)
        if detect_line is None:
            continue

        dst_image = dst_images / f'real_{image_path.name}'
        dst_label = dst_labels / f'real_{image_path.stem}.txt'
        shutil.copy2(image_path, dst_image)
        dst_label.write_text(detect_line)
        count += 1

    return count


def _copy_homemade_split(split: str) -> int:
    count = 0
    src_images = HOMEMADE_DATASET / 'images' / split
    src_labels = HOMEMADE_DATASET / 'labels' / split
    dst_images = COMBINED_DATASET / 'images' / split
    dst_labels = COMBINED_DATASET / 'labels' / split

    if not src_images.exists() or not src_labels.exists():
        return 0

    for image_path in sorted(src_images.glob('*')):
        if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
            continue

        label_path = src_labels / f'{image_path.stem}.txt'
        if not label_path.exists():
            continue

        dst_image = dst_images / f'home_{image_path.name}'
        dst_label = dst_labels / f'home_{image_path.stem}.txt'
        shutil.copy2(image_path, dst_image)
        shutil.copy2(label_path, dst_label)
        count += 1

    return count


def build_combined_dataset(mode: str = 'real-only') -> Path:
    _reset_dir(COMBINED_DATASET)
    _ensure_structure(COMBINED_DATASET)

    if mode == 'real-only':
        real_train = _copy_obb_split('train')
        real_val = _copy_obb_split('val')
        dataset_label = 'real-life-only'
        print(f'  real train/val: {real_train}/{real_val}')

    elif mode == 'mixed':
        synth_train = _copy_detect_split('train')
        synth_val = _copy_detect_split('val')
        real_train = _copy_obb_split('train')
        real_val = _copy_obb_split('val')
        dataset_label = 'mixed synthetic + real-life'
        print(f'  synthetic train/val: {synth_train}/{synth_val}')
        print(f'  real train/val: {real_train}/{real_val}')

    elif mode == 'homemade-only':
        home_train = _copy_homemade_split('train')
        home_val = _copy_homemade_split('val')
        dataset_label = 'homemade-only'
        print(f'  homemade train/val: {home_train}/{home_val}')

    elif mode == 'real-plus-homemade':
        real_train = _copy_obb_split('train')
        real_val = _copy_obb_split('val')
        home_train = _copy_homemade_split('train')
        home_val = _copy_homemade_split('val')
        dataset_label = 'real-life + homemade'
        print(f'  real train/val: {real_train}/{real_val}')
        print(f'  homemade train/val: {home_train}/{home_val}')

    elif mode == 'mixed-plus-homemade':
        synth_train = _copy_detect_split('train')
        synth_val = _copy_detect_split('val')
        real_train = _copy_obb_split('train')
        real_val = _copy_obb_split('val')
        home_train = _copy_homemade_split('train')
        home_val = _copy_homemade_split('val')
        dataset_label = 'mixed synthetic + real-life + homemade'
        print(f'  synthetic train/val: {synth_train}/{synth_val}')
        print(f'  real train/val: {real_train}/{real_val}')
        print(f'  homemade train/val: {home_train}/{home_val}')

    else:
        raise ValueError(f'Unsupported mode: {mode}')

    data_yaml = COMBINED_DATASET / 'data.yaml'
    data_yaml.write_text(
        '\n'.join(
            [
                f'path: {COMBINED_DATASET.as_posix()}',
                'train: images/train',
                'val: images/val',
                'nc: 1',
                'names:',
                '  - cube',
                '',
            ]
        )
    )

    print(f'Prepared detector dataset ({dataset_label}):')
    print(f'  yaml: {data_yaml}')
    return data_yaml


def export_and_copy_assets(best_model_path: Path) -> None:
    print('\nExporting detector model for Flutter...')
    model = YOLO(str(best_model_path))
    torchscript_path = Path(
        model.export(format='torchscript', imgsz=IMGSZ, optimize=False)
    )

    lite_path = torchscript_path.with_suffix('.ptl')
    lite_model = torch.jit.load(str(torchscript_path))
    lite_model = optimize_for_mobile(lite_model)
    lite_model._save_for_lite_interpreter(str(lite_path))

    APP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(torchscript_path, APP_MODELS_DIR / 'best.torchscript')
    shutil.copy2(lite_path, APP_MODELS_DIR / 'best.ptl')

    cube_labels = APP_MODELS_DIR / 'cube_labels.txt'
    if not cube_labels.exists():
        cube_labels.write_text('cube\n')

    print(f'  torchscript: {torchscript_path}')
    print(f'  lite: {lite_path}')
    print(f'  copied to: {APP_MODELS_DIR}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train the cube detector on real-life data or a mixed dataset.')
    parser.add_argument(
        '--mode',
        choices=(
            'real-only',
            'mixed',
            'homemade-only',
            'real-plus-homemade',
            'mixed-plus-homemade',
        ),
        default='real-plus-homemade',
        help='Choose which labeled datasets are combined for training.',
    )
    return parser.parse_args()


def main() -> None:
    multiprocessing.freeze_support()
    args = parse_args()

    if not DETECT_DATASET.exists() and args.mode in {'mixed', 'mixed-plus-homemade'}:
        raise FileNotFoundError(f'Missing synthetic dataset: {DETECT_DATASET}')
    if not OBB_DATASET.exists() and args.mode in {'real-only', 'mixed', 'real-plus-homemade', 'mixed-plus-homemade'}:
        raise FileNotFoundError(f'Missing real OBB dataset: {OBB_DATASET}')
    if args.mode in {'homemade-only', 'real-plus-homemade', 'mixed-plus-homemade'}:
        if not HOMEMADE_DATASET.exists():
            raise FileNotFoundError(
                f'Missing homemade labeled dataset: {HOMEMADE_DATASET}. '
                f'Run label_homemade_dataset.py first.'
            )

    print('CUDA available:', torch.cuda.is_available())
    print('Device:', DEVICE)

    data_yaml = build_combined_dataset(mode=args.mode)

    print('\nStarting detector training...')
    print(f'  weights: {BASE_WEIGHTS}')
    print(f'  epochs: {EPOCHS}')
    print(f'  batch: {BATCH}')
    print(f'  imgsz: {IMGSZ}')
    print(f'  mode: {args.mode}')
    print(f'  run name: {RUN_NAME}')

    model = YOLO(BASE_WEIGHTS)
    results = model.train(
        data=str(data_yaml),
        task='detect',
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        name=RUN_NAME,
        device=DEVICE,
        patience=PATIENCE,
        pretrained=True,
        workers=WORKERS,
        augment=True,
        verbose=True,
    )

    best_path = getattr(results, 'best', None)
    if not best_path:
        run_path = Path(getattr(results, 'save_dir', ROOT / 'runs' / 'detect' / RUN_NAME))
        best_path = run_path / 'weights' / 'best.pt'
    best_model_path = Path(str(best_path))

    print('\nTraining complete.')
    print(f'Best detector: {best_model_path}')

    if not best_model_path.exists():
        raise FileNotFoundError(f'Best model not found after training: {best_model_path}')

    export_and_copy_assets(best_model_path)


if __name__ == '__main__':
    main()
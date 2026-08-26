import argparse
import math
import shutil
from pathlib import Path

import pandas as pd


def angle_to_bin(angle, bin_size):
    angle = angle % 360
    bin_index = int(angle // bin_size)
    return bin_index


def bin_name(bin_index, bin_size):
    start = bin_index * bin_size
    end = start + bin_size - 1
    return f"{start:03d}_{end:03d}"


def create_classify_dataset(csv_path, images_root, output_root, bin_size=10, train_fraction=0.8, seed=42):
    csv_path = Path(csv_path)
    images_root = Path(images_root)
    output_root = Path(output_root)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV labels file not found: {csv_path}")
    if not images_root.exists():
        raise FileNotFoundError(f"Images folder not found: {images_root}")

    df = pd.read_csv(csv_path)
    if 'filename' not in df.columns or 'xRot' not in df.columns:
        raise ValueError('CSV must contain filename and xRot columns')

    bin_count = math.ceil(360 / bin_size)
    df['bin'] = df['xRot'].apply(lambda a: angle_to_bin(a, bin_size))
    df['class_name'] = df['bin'].apply(lambda b: bin_name(b, bin_size))

    class_names = sorted(df['class_name'].unique())
    if len(class_names) != bin_count:
        print(f'Notice: dataset contains {len(class_names)} bins out of {bin_count} total bins')

    train_df = df.sample(frac=train_fraction, random_state=seed)
    val_df = df.drop(train_df.index)

    def copy_images(split_df, split_name):
        print(f'Creating split {split_name} with {len(split_df)} images')
        for _, row in split_df.iterrows():
            src = images_root / row['filename']
            if not src.exists():
                raise FileNotFoundError(f'Missing image file: {src}')
            dst_dir = output_root / 'images' / split_name / row['class_name']
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_dir / row['filename'])

    output_root.mkdir(parents=True, exist_ok=True)
    copy_images(train_df, 'train')
    copy_images(val_df, 'val')

    names = class_names
    data_yaml = {
        'path': str(output_root.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(names),
        'names': names,
    }

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError('PyYAML is required. Install with pip install pyyaml') from exc

    with open(output_root / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f)

    print('Dataset created:')
    print(f'  root: {output_root.absolute()}')
    print(f'  classes: {len(names)}')
    print(f'  data yaml: {output_root / "data.yaml"}')
    print('Sample class names:')
    print(names[:min(len(names), 10)])
    return output_root


def main():
    parser = argparse.ArgumentParser(description='Create a YOLO classification dataset from Rubik cube orientation labels.')
    parser.add_argument('--csv', default='rubiks_cube_data/training/training/labels.csv', help='CSV with filename and xRot columns')
    parser.add_argument('--images', default='rubiks_cube_data/training/training/images', help='Source images folder')
    parser.add_argument('--output', default='classification_dataset', help='Output dataset root')
    parser.add_argument('--bin-size', type=int, default=10, help='Degrees per orientation class bin')
    parser.add_argument('--train-fraction', type=float, default=0.8, help='Train split fraction')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for train/val split')
    args = parser.parse_args()

    create_classify_dataset(args.csv, args.images, args.output, args.bin_size, args.train_fraction, args.seed)


if __name__ == '__main__':
    main()

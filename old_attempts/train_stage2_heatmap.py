from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
except ImportError as exc:
    raise RuntimeError(
        'Missing dependency: opencv-python (cv2). '
        'Activate rubik_training/venv or install with `pip install opencv-python`.'
    ) from exc

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:
    raise RuntimeError(
        'Missing dependency: torch. '
        'Activate rubik_training/venv or install with `pip install torch`.'
    ) from exc

try:
    import yaml
except ImportError as exc:
    raise RuntimeError('Missing dependency: pyyaml') from exc

try:
    from torch.utils.mobile_optimizer import optimize_for_mobile
except Exception:
    optimize_for_mobile = None


ROOT = Path(__file__).resolve().parent
APP_MODELS_DIR = ROOT.parent / 'solve_my_cube' / 'assets' / 'models'


@dataclass
class PoseSample:
    image_path: Path
    label_path: Path
    bbox_xywh: tuple[float, float, float, float]
    keypoints: list[tuple[float, float, int]]


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    raw = (device_arg or '').strip().lower()
    if raw in {'', 'cpu'}:
        return torch.device('cpu')

    if raw.isdigit():
        if not torch.cuda.is_available():
            print('CUDA is not available; falling back to CPU.')
            return torch.device('cpu')
        return torch.device(f'cuda:{raw}')

    if raw == 'cuda':
        if not torch.cuda.is_available():
            print('CUDA is not available; falling back to CPU.')
            return torch.device('cpu')
        return torch.device('cuda:0')

    if raw.startswith('cuda:'):
        if not torch.cuda.is_available():
            print('CUDA is not available; falling back to CPU.')
            return torch.device('cpu')
        return torch.device(raw)

    return torch.device(raw)


def _resolve_data_yaml(data_arg: str) -> Path:
    raw = (data_arg or '').strip()
    if not raw:
        raise ValueError('Empty --data value. Provide a dataset YAML path.')

    candidate = Path(raw)
    attempts: list[Path] = []

    if candidate.is_absolute():
        attempts.append(candidate)
    else:
        attempts.append((Path.cwd() / candidate).resolve())
        attempts.append((ROOT / candidate).resolve())
        if candidate.parent == Path('.'):
            attempts.append((ROOT / 'pose_dataset' / candidate.name).resolve())

    for path in attempts:
        if path.exists() and path.is_file():
            return path

    attempt_lines = '\n'.join(f'  - {p}' for p in attempts)
    raise FileNotFoundError(
        'Dataset YAML not found.\n'
        f'  provided: {data_arg}\n'
        f'  cwd: {Path.cwd()}\n'
        f'  tried:\n{attempt_lines}'
    )


def _load_data_yaml(data_yaml: Path) -> dict:
    if not data_yaml.exists():
        raise FileNotFoundError(f'Dataset YAML not found: {data_yaml}')
    with data_yaml.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f'Invalid YAML format in {data_yaml}')
    return data


def _preflight_dataset(data_yaml: Path, data: dict, expected_keypoints: int) -> None:
    dataset_root = Path(str(data.get('path', data_yaml.parent))).resolve()
    train_rel = data.get('train')
    val_rel = data.get('val')

    if not train_rel or not val_rel:
        raise ValueError(
            f'Dataset YAML must include both "train" and "val" entries: {data_yaml}'
        )

    train_images = (dataset_root / str(train_rel)).resolve()
    val_images = (dataset_root / str(val_rel)).resolve()
    train_labels = (dataset_root / 'labels' / 'train').resolve()
    val_labels = (dataset_root / 'labels' / 'val').resolve()

    missing = [
        p for p in (train_images, val_images, train_labels, val_labels) if not p.exists()
    ]
    if missing:
        missing_str = '\n'.join(f'  - {p}' for p in missing)
        raise FileNotFoundError(
            'Dataset structure is incomplete. Missing required directories:\n'
            f'{missing_str}'
        )

    kpt_shape = data.get('kpt_shape')
    if isinstance(kpt_shape, list) and kpt_shape:
        kpt_count = int(kpt_shape[0])
        if kpt_count != expected_keypoints:
            raise ValueError(
                'Keypoint count mismatch between CLI and dataset YAML.\n'
                f'  --num-keypoints: {expected_keypoints}\n'
                f'  kpt_shape[0]: {kpt_count}\n'
                'Use matching values to avoid malformed labels/targets.'
            )

    train_image_count = sum(
        1
        for p in train_images.glob('*')
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}
    )
    val_image_count = sum(
        1
        for p in val_images.glob('*')
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}
    )
    train_label_count = sum(1 for _ in train_labels.glob('*.txt'))
    val_label_count = sum(1 for _ in val_labels.glob('*.txt'))

    print('Dataset preflight check:')
    print(f'  yaml: {data_yaml}')
    print(f'  root: {dataset_root}')
    print(f'  train images/labels: {train_image_count}/{train_label_count}')
    print(f'  val images/labels: {val_image_count}/{val_label_count}')


def _parse_pose_line(line: str, num_keypoints: int) -> tuple[tuple[float, float, float, float], list[tuple[float, float, int]]] | None:
    parts = line.strip().split()
    if len(parts) < 5 + num_keypoints * 3:
        return None

    values = [float(v) for v in parts]
    bbox = (values[1], values[2], values[3], values[4])
    keypoints: list[tuple[float, float, int]] = []
    start = 5
    for i in range(num_keypoints):
        x = values[start + 3 * i]
        y = values[start + 3 * i + 1]
        v = int(values[start + 3 * i + 2])
        keypoints.append((x, y, v))
    return bbox, keypoints


def _read_pose_sample(label_path: Path, num_keypoints: int) -> tuple[tuple[float, float, float, float], list[tuple[float, float, int]]] | None:
    best: tuple[tuple[float, float, float, float], list[tuple[float, float, int]]] | None = None
    best_visible = -1
    for line in label_path.read_text(encoding='utf-8').splitlines():
        parsed = _parse_pose_line(line, num_keypoints)
        if parsed is None:
            continue
        _, kpts = parsed
        visible = sum(1 for _, _, v in kpts if v > 0)
        if visible > best_visible:
            best = parsed
            best_visible = visible
    return best


def _gaussian_2d(height: int, width: int, center_x: float, center_y: float, sigma: float) -> torch.Tensor:
    yy = torch.arange(height, dtype=torch.float32).view(height, 1)
    xx = torch.arange(width, dtype=torch.float32).view(1, width)
    return torch.exp(-((xx - center_x) ** 2 + (yy - center_y) ** 2) / (2.0 * sigma * sigma))


class RubiksHeatmapDataset(Dataset):
    def __init__(
        self,
        split: str,
        data_yaml: Path,
        num_keypoints: int,
        image_size: int,
        heatmap_size: int,
        sigma: float,
        crop_scale: float,
        min_visible: int,
    ) -> None:
        self.split = split
        self.num_keypoints = num_keypoints
        self.image_size = image_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.crop_scale = crop_scale
        self.min_visible = min_visible
        self._warn_count = 0

        data = _load_data_yaml(data_yaml)
        dataset_root = Path(str(data.get('path', data_yaml.parent))).resolve()
        split_rel = data.get(split)
        if not split_rel:
            raise ValueError(f'Missing "{split}" entry in {data_yaml}')

        images_dir = (dataset_root / split_rel).resolve()
        labels_dir = dataset_root / 'labels' / split
        if not images_dir.exists():
            raise FileNotFoundError(f'Images folder not found: {images_dir}')
        if not labels_dir.exists():
            raise FileNotFoundError(f'Labels folder not found: {labels_dir}')

        samples: list[PoseSample] = []
        for image_path in sorted(images_dir.glob('*')):
            if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
                continue
            label_path = labels_dir / f'{image_path.stem}.txt'
            if not label_path.exists():
                continue

            parsed = _read_pose_sample(label_path, num_keypoints)
            if parsed is None:
                continue
            bbox, keypoints = parsed
            if not all(math.isfinite(v) for v in bbox):
                continue

            cx_n, cy_n, bw_n, bh_n = bbox
            if bw_n <= 0.0 or bh_n <= 0.0:
                continue

            visible = sum(1 for _, _, v in keypoints if v > 0)
            if visible < min_visible:
                continue

            samples.append(
                PoseSample(
                    image_path=image_path,
                    label_path=label_path,
                    bbox_xywh=bbox,
                    keypoints=keypoints,
                )
            )

        if not samples:
            raise RuntimeError(
                f'No usable samples for split={split}. Check labels and min_visible ({min_visible}).'
            )

        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _build_valid_crop(
        self,
        image: torch.Tensor,
        cx: float,
        cy: float,
        side: float,
    ) -> tuple[torch.Tensor, int, int]:
        h, w = image.shape[:2]
        x0 = cx - side / 2.0
        y0 = cy - side / 2.0
        x1 = cx + side / 2.0
        y1 = cy + side / 2.0

        # Ceil is required for negative-side padding so fractional negatives
        # do not survive as -1 indices after integer conversion.
        pad_left = max(0, int(math.ceil(-x0)))
        pad_top = max(0, int(math.ceil(-y0)))
        pad_right = max(0, int(math.ceil(x1 - w)))
        pad_bottom = max(0, int(math.ceil(y1 - h)))

        if pad_left or pad_top or pad_right or pad_bottom:
            image = cv2.copyMakeBorder(
                image,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REPLICATE,
            )
            x0 += pad_left
            y0 += pad_top
            x1 += pad_left
            y1 += pad_top

        h2, w2 = image.shape[:2]
        x0i = max(0, min(int(math.floor(x0)), w2 - 1))
        y0i = max(0, min(int(math.floor(y0)), h2 - 1))
        x1i = max(1, min(int(math.ceil(x1)), w2))
        y1i = max(1, min(int(math.ceil(y1)), h2))

        if x1i <= x0i:
            x0i = max(0, min(int(round(cx)) - 4, w2 - 1))
            x1i = min(w2, x0i + 8)
        if y1i <= y0i:
            y0i = max(0, min(int(round(cy)) - 4, h2 - 1))
            y1i = min(h2, y0i + 8)

        crop = image[y0i:y1i, x0i:x1i]
        if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
            raise RuntimeError(
                f'Invalid crop after clamping (shape={crop.shape}, x0={x0i}, y0={y0i}, x1={x1i}, y1={y1i})'
            )
        return crop, x0i, y0i

    def _load_item(self, sample: PoseSample) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f'Unable to read image: {sample.image_path}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        h, w = image.shape[:2]
        cx_n, cy_n, bw_n, bh_n = sample.bbox_xywh
        cx = cx_n * w
        cy = cy_n * h
        bw = max(2.0, bw_n * w)
        bh = max(2.0, bh_n * h)

        side = max(bw, bh) * self.crop_scale
        side = max(8.0, side)

        crop, x0i, y0i = self._build_valid_crop(image, cx, cy, side)

        crop_h, crop_w = crop.shape[:2]
        resized = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        image_tensor = torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0

        heatmaps = torch.zeros(
            (self.num_keypoints, self.heatmap_size, self.heatmap_size),
            dtype=torch.float32,
        )
        vis_mask = torch.zeros((self.num_keypoints, 1, 1), dtype=torch.float32)

        sx = self.image_size / float(crop_w)
        sy = self.image_size / float(crop_h)
        hm_scale = self.heatmap_size / float(self.image_size)

        for kpt_idx, (kx_n, ky_n, visible) in enumerate(sample.keypoints):
            if visible <= 0:
                continue

            kx = kx_n * w
            ky = ky_n * h
            kx_crop = (kx - x0i) * sx
            ky_crop = (ky - y0i) * sy

            if kx_crop < 0.0 or kx_crop >= self.image_size or ky_crop < 0.0 or ky_crop >= self.image_size:
                continue

            hm_x = kx_crop * hm_scale
            hm_y = ky_crop * hm_scale
            heatmaps[kpt_idx] = _gaussian_2d(
                self.heatmap_size,
                self.heatmap_size,
                hm_x,
                hm_y,
                self.sigma,
            )
            vis_mask[kpt_idx, 0, 0] = 1.0

        return image_tensor, heatmaps, vis_mask

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_tries = min(8, len(self.samples))
        failures: list[str] = []
        for offset in range(max_tries):
            sample = self.samples[(index + offset) % len(self.samples)]
            try:
                return self._load_item(sample)
            except Exception as exc:
                failures.append(f'{sample.image_path.name}: {exc}')
                if self._warn_count < 20:
                    print(f'[dataset warning] Skipping sample {sample.image_path.name}: {exc}')
                    self._warn_count += 1

        details = '\n'.join(f'  - {m}' for m in failures)
        raise RuntimeError(
            'Failed to produce a valid training sample after retries.\n'
            f'{details}'
        )


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyUNetHeatmap(nn.Module):
    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.enc1 = ConvBlock(3, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.pool = nn.MaxPool2d(2)

        self.mid = ConvBlock(128, 192)

        self.up3 = nn.ConvTranspose2d(192, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32)

        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        m = self.mid(self.pool(e3))

        d3 = self.up3(m)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = self.head(d1)
        return out


def _loss_with_visibility(pred: torch.Tensor, target: torch.Tensor, vis_mask: torch.Tensor) -> torch.Tensor:
    pred_sigmoid = torch.sigmoid(pred)
    mse = (pred_sigmoid - target) ** 2
    weighted = mse * vis_mask
    denom = vis_mask.sum() * target.shape[-1] * target.shape[-2]
    denom = torch.clamp(denom, min=1.0)
    return weighted.sum() / denom


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for images, heatmaps, vis_mask in loader:
        images = images.to(device)
        heatmaps = heatmaps.to(device)
        vis_mask = vis_mask.to(device)

        logits = model(images)
        if logits.shape[-1] != heatmaps.shape[-1] or logits.shape[-2] != heatmaps.shape[-2]:
            logits = F.interpolate(logits, size=heatmaps.shape[-2:], mode='bilinear', align_corners=False)

        loss = _loss_with_visibility(logits, heatmaps, vis_mask)
        total += float(loss.item())
        count += 1

    if count == 0:
        return float('inf')
    return total / count


def _export_mobile(model: nn.Module, image_size: int, out_dir: Path, copy_to_app: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scripted_path = out_dir / 'stage2_heatmap.torchscript'
    lite_path = out_dir / 'stage2_heatmap.ptl'

    model = model.cpu().eval()
    example = torch.rand(1, 3, image_size, image_size)
    scripted = torch.jit.trace(model, example)
    scripted = torch.jit.freeze(scripted)
    scripted.save(str(scripted_path))

    if optimize_for_mobile is not None:
        lite = optimize_for_mobile(scripted)
        lite._save_for_lite_interpreter(str(lite_path))

    if copy_to_app:
        APP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        app_ts = APP_MODELS_DIR / scripted_path.name
        app_ptl = APP_MODELS_DIR / lite_path.name
        app_ts.write_bytes(scripted_path.read_bytes())
        if lite_path.exists():
            app_ptl.write_bytes(lite_path.read_bytes())


def _sanity_check_dataset(dataset: RubiksHeatmapDataset, sample_count: int, seed: int) -> None:
    if sample_count <= 0:
        return

    rng = random.Random(seed)
    n = len(dataset)
    sample_count = min(sample_count, n)
    chosen = list(range(n)) if sample_count == n else rng.sample(range(n), sample_count)

    for idx in chosen:
        image_tensor, heatmaps, vis_mask = dataset[idx]
        if image_tensor.shape != (3, dataset.image_size, dataset.image_size):
            raise RuntimeError(
                f'Unexpected image tensor shape at idx={idx}: {tuple(image_tensor.shape)}'
            )
        if heatmaps.shape != (dataset.num_keypoints, dataset.heatmap_size, dataset.heatmap_size):
            raise RuntimeError(
                f'Unexpected heatmap tensor shape at idx={idx}: {tuple(heatmaps.shape)}'
            )
        if vis_mask.shape != (dataset.num_keypoints, 1, 1):
            raise RuntimeError(
                f'Unexpected visibility mask shape at idx={idx}: {tuple(vis_mask.shape)}'
            )

    print(f'Sanity check passed for {sample_count} samples in split={dataset.split}.')


def _assert_checkpoint_compatible(checkpoint: dict, args: argparse.Namespace) -> None:
    expected = {
        'num_keypoints': args.num_keypoints,
        'img_size': args.img_size,
        'heatmap_size': args.heatmap_size,
    }
    mismatches: list[str] = []
    for key, expected_value in expected.items():
        saved_value = checkpoint.get(key)
        if saved_value is None:
            continue
        if int(saved_value) != int(expected_value):
            mismatches.append(
                f'  - {key}: checkpoint={saved_value}, current={expected_value}'
            )

    if mismatches:
        details = '\n'.join(mismatches)
        raise RuntimeError(
            'Checkpoint is incompatible with current run arguments.\n'
            f'{details}\n'
            'Use a different --out-dir, or run with --reset to ignore existing checkpoints.'
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train Stage 2 cube corner heatmap model.')
    parser.add_argument('--data', default=str(ROOT / 'pose_dataset' / 'data.yaml'), help='Pose dataset YAML path.')
    parser.add_argument('--num-keypoints', type=int, default=8, help='Number of cube corner keypoints.')
    parser.add_argument('--img-size', type=int, default=128, help='Input image size after crop-resize.')
    parser.add_argument('--heatmap-size', type=int, default=64, help='Output heatmap size.')
    parser.add_argument('--sigma', type=float, default=1.8, help='Gaussian sigma for keypoint targets.')
    parser.add_argument('--crop-scale', type=float, default=1.25, help='Scale factor around GT bbox before resizing.')
    parser.add_argument('--min-visible', type=int, default=4, help='Minimum visible keypoints required to keep a sample.')

    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')

    parser.add_argument('--out-dir', default=str(ROOT / 'artifacts' / 'stage2_heatmap'), help='Output folder for checkpoints and exports.')
    parser.add_argument('--export-mobile', action='store_true', help='Export best checkpoint to TorchScript and PTL after training.')
    parser.add_argument('--copy-to-app-assets', action='store_true', help='Copy exported Stage 2 model files to solve_my_cube/assets/models.')
    parser.add_argument('--preflight-only', action='store_true', help='Run dataset/device checks and exit without training.')
    parser.add_argument('--sanity-samples', type=int, default=64, help='Number of random samples per split to validate before training. Set 0 to disable.')
    parser.add_argument('--sanity-only', action='store_true', help='Run dataset sanity checks and exit before training.')
    parser.add_argument('--no-resume', action='store_true', help='Disable automatic resume from last checkpoint.')
    parser.add_argument('--reset', action='store_true', help='Alias for --no-resume to start a fresh run in the same out-dir.')
    parser.add_argument('--export-only', action='store_true', help='Skip training and export Stage 2 model from existing checkpoint.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _seed_all(args.seed)

    data_yaml = _resolve_data_yaml(args.data)
    data_config = _load_data_yaml(data_yaml)
    _preflight_dataset(data_yaml, data_config, args.num_keypoints)

    device = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.preflight_only:
        print('Preflight completed successfully. Exiting without training.')
        return

    train_ds = RubiksHeatmapDataset(
        split='train',
        data_yaml=data_yaml,
        num_keypoints=args.num_keypoints,
        image_size=args.img_size,
        heatmap_size=args.heatmap_size,
        sigma=args.sigma,
        crop_scale=args.crop_scale,
        min_visible=args.min_visible,
    )
    val_ds = RubiksHeatmapDataset(
        split='val',
        data_yaml=data_yaml,
        num_keypoints=args.num_keypoints,
        image_size=args.img_size,
        heatmap_size=args.heatmap_size,
        sigma=args.sigma,
        crop_scale=args.crop_scale,
        min_visible=args.min_visible,
    )

    _sanity_check_dataset(train_ds, args.sanity_samples, args.seed)
    _sanity_check_dataset(val_ds, args.sanity_samples, args.seed + 1)

    if args.sanity_only:
        print('Sanity-only mode completed successfully. Exiting before training.')
        return

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = TinyUNetHeatmap(out_channels=args.num_keypoints).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float('inf')
    best_path = out_dir / 'best.pt'
    last_path = out_dir / 'last.pt'
    start_epoch = 1

    should_resume = not (args.no_resume or args.reset)
    if should_resume and last_path.exists():
        print(f'Resuming from checkpoint: {last_path}')
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict):
            raise RuntimeError(f'Invalid checkpoint format in {last_path}')

        _assert_checkpoint_compatible(checkpoint, args)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer_state = checkpoint.get('optimizer_state_dict')
        if optimizer_state:
            optimizer.load_state_dict(optimizer_state)

        start_epoch = int(checkpoint.get('epoch', 0)) + 1
        best_val = float(checkpoint.get('best_val_loss', checkpoint.get('val_loss', best_val)))

        if start_epoch > args.epochs:
            print(
                'Checkpoint already reached or exceeded requested epochs. '
                f'(start_epoch={start_epoch}, epochs={args.epochs})'
            )
            if args.export_mobile:
                export_source = best_path if best_path.exists() else last_path
                export_checkpoint = torch.load(export_source, map_location='cpu', weights_only=False)
                model.load_state_dict(export_checkpoint['model_state_dict'])
                _export_mobile(model, args.img_size, out_dir, args.copy_to_app_assets)
                print(f'Export complete from: {export_source}')
            print('Use a larger --epochs value to continue, or --reset for a fresh run.')
            return

    if args.export_only:
        export_source = best_path if best_path.exists() else last_path
        if not export_source.exists():
            raise FileNotFoundError(
                f'No checkpoint found for export. Expected one of: {best_path}, {last_path}'
            )
        export_checkpoint = torch.load(export_source, map_location='cpu', weights_only=False)
        model.load_state_dict(export_checkpoint['model_state_dict'])
        _export_mobile(model, args.img_size, out_dir, args.copy_to_app_assets)
        print(f'Export-only complete from: {export_source}')
        return

    print('Starting Stage 2 heatmap training')
    print(f'  train samples: {len(train_ds)}')
    print(f'  val samples: {len(val_ds)}')
    print(f'  device: {device}')
    print(f'  epochs: {args.epochs}')
    print(f'  start epoch: {start_epoch}')
    print(f'  auto-resume: {should_resume}')
    print(f'  image/heatmap size: {args.img_size}/{args.heatmap_size}')

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_total = 0.0
        train_steps = 0

        for images, heatmaps, vis_mask in train_loader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            vis_mask = vis_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape[-1] != heatmaps.shape[-1] or logits.shape[-2] != heatmaps.shape[-2]:
                logits = F.interpolate(logits, size=heatmaps.shape[-2:], mode='bilinear', align_corners=False)

            loss = _loss_with_visibility(logits, heatmaps, vis_mask)
            loss.backward()
            optimizer.step()

            train_total += float(loss.item())
            train_steps += 1

        train_loss = train_total / max(1, train_steps)
        val_loss = _evaluate(model, val_loader, device)
        print(f'Epoch {epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}')

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'num_keypoints': args.num_keypoints,
            'img_size': args.img_size,
            'heatmap_size': args.heatmap_size,
            'sigma': args.sigma,
            'best_val_loss': best_val,
        }
        torch.save(checkpoint, last_path)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(checkpoint, best_path)
            print(f'  New best checkpoint: {best_path} (val={best_val:.6f})')

    print('Training complete.')
    print(f'  best: {best_path}')
    print(f'  last: {last_path}')

    if args.export_mobile:
        best_checkpoint = torch.load(best_path, map_location='cpu', weights_only=False)
        model.load_state_dict(best_checkpoint['model_state_dict'])
        _export_mobile(model, args.img_size, out_dir, args.copy_to_app_assets)
        print('Export complete.')


if __name__ == '__main__':
    main()

from __future__ import annotations

from pathlib import Path
import shutil

import torch
from torch import nn
from torch.utils.mobile_optimizer import optimize_for_mobile

ROOT = Path(__file__).resolve().parent
APP_MODELS_DIR = ROOT.parent / 'solve_my_cube' / 'assets' / 'models'
DEFAULT_SOURCE = APP_MODELS_DIR / 'best.torchscript'


class TupleOutputWrapper(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor):
        out = self.base(x)
        if isinstance(out, tuple):
            return out
        return (out,)


class TensorOutputWrapper(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor):
        out = self.base(x)
        if isinstance(out, tuple):
            return out[0]
        return out


def _save_wrapped_models(wrapper: nn.Module, out_torchscript: Path, out_ptl: Path) -> None:
    wrapper.eval()
    example = torch.rand(1, 3, 640, 640)
    scripted_wrapper = torch.jit.trace(wrapper, example)
    scripted_wrapper = torch.jit.freeze(scripted_wrapper)
    scripted_wrapper.save(str(out_torchscript))
    lite_model = optimize_for_mobile(scripted_wrapper)
    lite_model._save_for_lite_interpreter(str(out_ptl))


def convert_for_flutter(source_path: Path) -> tuple[Path, Path, Path, Path]:
    if not source_path.exists():
        raise FileNotFoundError(f'Model not found: {source_path}')

    print(f'Loading source model: {source_path}')
    source_model = torch.jit.load(str(source_path), map_location='cpu')
    source_model.eval()

    out_torchscript = source_path.with_name('best.torchscript')
    out_ptl = source_path.with_name('best.ptl')

    tuple_wrapper = TupleOutputWrapper(source_model)
    _save_wrapped_models(tuple_wrapper, out_torchscript, out_ptl)

    out_tensor_torchscript = source_path.with_name('best_tensor.torchscript')
    out_tensor_ptl = source_path.with_name('best_tensor.ptl')
    tensor_wrapper = TensorOutputWrapper(source_model)
    _save_wrapped_models(tensor_wrapper, out_tensor_torchscript, out_tensor_ptl)

    return out_torchscript, out_ptl, out_tensor_torchscript, out_tensor_ptl


def main() -> None:
    APP_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    source = DEFAULT_SOURCE
    out_torchscript, out_ptl, out_tensor_torchscript, out_tensor_ptl = convert_for_flutter(source)

    # Keep label file present for plugin API.
    labels_path = APP_MODELS_DIR / 'cube_labels.txt'
    if not labels_path.exists():
        labels_path.write_text('cube\n', encoding='utf-8')

    # Make sure outputs are in the app asset folder even if source came from elsewhere.
    dst_torchscript = APP_MODELS_DIR / 'best.torchscript'
    dst_ptl = APP_MODELS_DIR / 'best.ptl'
    dst_tensor_torchscript = APP_MODELS_DIR / 'best_tensor.torchscript'
    dst_tensor_ptl = APP_MODELS_DIR / 'best_tensor.ptl'
    if out_torchscript.resolve() != dst_torchscript.resolve():
        shutil.copy2(out_torchscript, dst_torchscript)
    if out_ptl.resolve() != dst_ptl.resolve():
        shutil.copy2(out_ptl, dst_ptl)
    if out_tensor_torchscript.resolve() != dst_tensor_torchscript.resolve():
        shutil.copy2(out_tensor_torchscript, dst_tensor_torchscript)
    if out_tensor_ptl.resolve() != dst_tensor_ptl.resolve():
        shutil.copy2(out_tensor_ptl, dst_tensor_ptl)

    print('Prepared Flutter detector assets:')
    print(f'  {dst_torchscript}')
    print(f'  {dst_ptl}')
    print(f'  {dst_tensor_torchscript}')
    print(f'  {dst_tensor_ptl}')


if __name__ == '__main__':
    main()

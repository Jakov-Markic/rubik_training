import os
import torch
from ultralytics import YOLO

print('cwd', os.getcwd())
print('exists', os.path.exists('yolo26n.pt'))
try:
    m = torch.load('yolo26n.pt', map_location='cpu')
    print('torch.load ok', type(m))
    if isinstance(m, dict):
        print('keys', list(m.keys())[:20])
    if hasattr(m, 'yaml'):
        print('has yaml', m.yaml)
except Exception as e:
    print('torch.load failed', repr(e))

try:
    y = YOLO('yolo26n.pt')
    print('YOLO load ok', type(y))
    print('yaml', getattr(y.model, 'yaml', None))
    print('nc', getattr(y.model, 'nc', None))
    print('autoshape', hasattr(y, 'autoshape'))
except Exception as e:
    print('YOLO() load failed', repr(e))

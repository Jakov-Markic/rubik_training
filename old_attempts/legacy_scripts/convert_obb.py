# convert_obb.py (FIXED)
import os
from datasets import load_dataset
from pathlib import Path
import yaml
from sklearn.model_selection import train_test_split
import cv2
import numpy as np
from PIL import ImageFile

# Allow truncated images to load partially
ImageFile.LOAD_TRUNCATED_IMAGES = True

print("Loading OBB dataset from HuggingFace...")
dataset = load_dataset("Alabi-Ayobami/rubiks-cube-obb")

# Create YOLOv8 directory structure
base_path = Path("obb_dataset")
# Clear existing
import shutil
if base_path.exists():
    shutil.rmtree(base_path)

for split in ['train', 'val']:
    (base_path / 'images' / split).mkdir(parents=True, exist_ok=True)
    (base_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

# Split indices
indices = list(range(len(dataset['train'])))
train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

print(f"Training samples: {len(train_idx)}")
print(f"Validation samples: {len(val_idx)}")

# Process images
total_success = 0
for split_name, idx_list in [('train', train_idx), ('val', val_idx)]:
    print(f"\nProcessing {split_name} split...")
    
    count = 0
    for idx in idx_list:
        try:
            sample = dataset['train'][idx]
            img = sample['image']
            
            # Get image dimensions
            if hasattr(img, 'size'):
                img_w, img_h = img.size
                img_array = np.array(img)
            else:
                img_h, img_w = img.shape[:2]
                img_array = img
            
            # Save image
            img_filename = f'cube_{count:06d}.jpg'
            img_path = base_path / 'images' / split_name / img_filename
            
            if len(img_array.shape) == 3 and img_array.shape[-1] == 3:
                cv2.imwrite(str(img_path), cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
            else:
                cv2.imwrite(str(img_path), img_array)
            
            # Convert annotations - USE CORRECT KEYS
            label_path = base_path / 'labels' / split_name / f'cube_{count:06d}.txt'
            
            # Get the bboxes and categories
            bboxes = sample.get('objects_bbox', [])
            categories = sample.get('objects_category_id', [])
            
            with open(label_path, 'w') as f:
                for bbox, category in zip(bboxes, categories):
                    if len(bbox) == 8:
                        # Already normalized [x1,y1,x2,y2,x3,y3,x4,y4]
                        line = f"{category} " + " ".join(f"{c:.6f}" for c in bbox)
                        f.write(line + "\n")
                    elif len(bbox) == 4:
                        # Regular bbox [x, y, w, h]
                        x, y, w, h = bbox
                        x1, y1 = x, y
                        x2, y2 = x + w, y
                        x3, y3 = x + w, y + h
                        x4, y4 = x, y + h
                        line = f"{category} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x3:.6f} {y3:.6f} {x4:.6f} {y4:.6f}"
                        f.write(line + "\n")
            
            count += 1
            total_success += 1
            
        except Exception as e:
            print(f"  Error at idx {idx}: {e}")
            continue

# Create data.yaml
# Find number of unique classes
all_categories = set()
for idx in train_idx[:50]:  # Check first 50 samples
    sample = dataset['train'][idx]
    all_categories.update(sample.get('objects_category_id', []))

nc = max(all_categories) + 1 if all_categories else 1
print(f"\nNumber of classes detected: {nc}")

yaml_content = {
    'path': str(base_path.absolute()),
    'train': 'images/train',
    'val': 'images/val',
    'nc': nc,
    'names': [f'class_{i}' for i in range(nc)]
}

with open(base_path / 'data.yaml', 'w') as f:
    yaml.dump(yaml_content, f, default_flow_style=False)

print(f"\n{'='*50}")
print(f"Conversion complete!")
print(f"Total images saved: {total_success}")
print(f"Dataset saved to: {base_path.absolute()}")

# Verify one label file
label_files = list((base_path / 'labels' / 'train').glob('*.txt'))
if label_files:
    with open(label_files[0], 'r') as f:
        content = f.read()
        print(f"\nSample label file content:")
        print(content[:200])
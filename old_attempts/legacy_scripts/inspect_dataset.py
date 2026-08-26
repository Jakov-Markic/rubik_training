# inspect_dataset.py
import os
import pandas as pd
import json
from pathlib import Path

dataset_path = Path("rubiks_cube_data")

print("=== Dataset Structure ===")
for root, dirs, files in os.walk(dataset_path):
    level = root.replace(str(dataset_path), '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    if files:
        subindent = ' ' * 2 * (level + 1)
        # Show first 5 files
        for f in files[:5]:
            print(f"{subindent}{f}")
        if len(files) > 5:
            print(f"{subindent}... and {len(files) - 5} more files")

# Check if there's a CSV annotation file
csv_files = list(dataset_path.glob("*.csv"))
if csv_files:
    print("\n=== CSV Annotation Sample ===")
    df = pd.read_csv(csv_files[0])
    print(df.head())
    print(f"\nColumns: {df.columns.tolist()}")
# Create a Python script: download_dataset.py
import kagglehub
import os
import shutil

# Download the dataset
print("Downloading Rubik's Cube dataset...")
path = kagglehub.dataset_download("bjoernjostein/rubix-cube")
print(f"Downloaded to: {path}")

# Copy to your training folder
dataset_dir = "rubiks_cube_data"
os.makedirs(dataset_dir, exist_ok=True)

# Copy files
for item in os.listdir(path):
    src = os.path.join(path, item)
    dst = os.path.join(dataset_dir, item)
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)

print(f"Dataset copied to: {dataset_dir}")
print("Files in dataset:")
for item in os.listdir(dataset_dir):
    print(f"  - {item}")
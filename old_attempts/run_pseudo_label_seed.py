from pathlib import Path
import sys

root = Path("c:/Users/User/Desktop/SolveMeCube/rubik_training")
sys.path.insert(0, str(root))

import pseudo_label_real_cube_images as mod

sys.argv = [
    "pseudo_label_real_cube_images.py",
    "--model",
    str(root / "runs/pose/runs/pose/seed_8pt_homemade/weights/best.pt"),
    "--source",
    str(root / "detect_dataset_final/images"),
    "--output",
    str(root / "detect_dataset_final/pseudo_labels"),
    "--split",
    "train",
    "--conf",
    "0.15",
    "--imgsz",
    "640",
]

mod.main()

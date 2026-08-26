# rubik_training

Python/Ultralytics training pipeline for the pose model that
[SolveMyCube](https://github.com/Jakov-Markic/SolveMyCube) uses to detect a
Rubik's cube and its 8 corner keypoints from a phone camera frame: video →
labeled frames → YOLO-pose dataset → trained model → TFLite export the app
loads.

## Related repos

This came out of a single local working directory that also held two other
projects, now split into separate repos:

- **[SolveMyCube](https://github.com/Jakov-Markic/SolveMyCube)** — the
  Flutter app that loads the model this pipeline trains.
- **[rubik_training_cpp](https://github.com/Jakov-Markic/rubik_training_cpp)**
  — an experimental C++/LibTorch port of this same pipeline.

`README_TRAINING.md` still references sibling folders from that original
layout (`../shared_datasets/`, `../solve_my_cube/`, `../rubik_training_cpp/`)
that aren't part of this repo and won't exist in a fresh clone. Clone all
three side by side, in a common parent folder, to make those paths resolve
as written.

## What's not in this repo

`.gitignore` deliberately strips:

- **All images/video** (`*.jpg`, `*.png`, `*.mp4`, ...) — the training data
  includes images sourced from Kaggle that aren't ours to redistribute. This
  is extension-based rather than folder-based, so it also catches
  Ultralytics' own training-diagnostic mosaics (`val_batch*.jpg`), which
  embed the dataset images.
- **All model weights/exports** (`*.pt`, `*.tflite`, `*.torchscript`,
  `*.ptl`, `*.onnx`) — keeps the repo small and code-only. Share a trained
  model separately (a GitHub Release, cloud storage) if you need to hand it
  to someone.
- `venv/`.

A fresh clone therefore gives you the pipeline's code but no data and no
trained model — you'll need your own labeled cube photos/frames before
`--prepare`/training does anything useful. See "Adding more training data
from video" in `README_TRAINING.md` for how the original dataset was built.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\pip install -r requirements.txt
```

That installs CPU-only `torch`. For GPU training (CUDA 12.1), install the
CUDA build instead:

```powershell
.\venv\Scripts\pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

## Usage

**[README_TRAINING.md](README_TRAINING.md)** is the full pipeline
walkthrough: recording/extracting video frames, pseudo-labeling, labeling in
CVAT, merging datasets, training, and exporting a model the Flutter app can
load. It also covers the repo layout (`old_attempts/` vs. the active
root-level scripts) and a couple of known pitfalls in Ultralytics' output
paths worth knowing before you run a full training job.

Quick summary of the active pipeline, in order:

| Script | Purpose |
|---|---|
| `extract_video_frames.py` | Video clips → labelable JPEG frames |
| `dedupe_similar_frames.py` | Thin near-duplicate frames before labeling |
| `pseudo_label_real_cube_images.py` | Pre-label frames with the current model, for faster review |
| `yolo_pose_to_coco_keypoints.py` | Convert pseudo-labels to a COCO JSON for CVAT upload |
| `check_keypoint_label_consistency.py` / `visualize_keypoint_labels.py` | QA on a CVAT COCO-keypoints export |
| `train_cube_pose_8pt.py --prepare` | Merge labeled datasets, train the pose model, and (optionally) export it |
| `colab_export_tflite.py` | Colab notebook cells to produce the TFLite the app actually loads |

`old_attempts/` holds earlier architectures and experiments (two-stage
detector+heatmap, OBB, classification, the Kaggle pseudo-label attempt) —
kept for reference, not needed to retrain or redeploy the current model.

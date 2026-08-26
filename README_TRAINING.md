# Rubik Training Usage

## Current workflow: single-stage 8-keypoint pose model (Flutter-connected)

The active entrypoint is `train_cube_pose_8pt.py`. This trains the model the
Flutter app actually loads (`RubikDetector` in
`solve_my_cube/lib/services/detector_service.dart`) — one YOLO-pose model
that outputs the cube bbox + 8 corners directly (no separate detector +
heatmap stages), using the manually-corrected CVAT labels in
`../shared_datasets/real_keypoints/` (homemade photos) +
`../shared_datasets/keypoints2/` (real_cube photos, images sourced from
`../shared_datasets/detect_dataset_final/pseudo_labels/`) +
`../shared_datasets/video_coco/` (labeled video frames). All dataset folders
live in `shared_datasets/`, a sibling of `rubik_training/` and
`rubik_training_cpp/`, so both the Python and the experimental C++/LibTorch
pipeline (`rubik_training_cpp/`, see its `README_CPP.md`) read/write the same
data instead of each keeping a separate copy. Kaggle pseudo-labels are
intentionally excluded — mixing ~2000 noisy self-labeled images with a much
smaller set of precise ones does more harm than good (see `old_attempts/`
below).

**Known pitfall, fixed 2026-08-20**: `coco_keypoints_to_yolo_pose.py` (and
`merge_coco_keypoints_datasets.py`) used to never clear their output
directories before writing. Since training reads those directories directly
(not a manifest), every past `--prepare` run's files silently accumulated
underneath the current ones — `pose_dataset_combined_cvat_8pt/` had grown to
2404 images (including 1887 leftover Kaggle-tagged ones from a much earlier
experiment) before this was caught and fixed. **`runs/pose/cube_corners_8pt_cvat_v4`
— the currently-deployed model — was trained on that contaminated set**
(confirmed via its `args.yaml` timestamp landing inside the same regeneration
that left the stale files in place). The dataset has since been regenerated
clean (183 images: `real_life`/`real_cube`/`extra1` only, 164 train / 19 val)
and both scripts now clear their output directories first, so this can't
recur. **Retrained on the clean dataset 2026-08-24 as `cube_corners_8pt_cvat_v5`**
(pose mAP50-95 0.633 on val) — see "Deploying a trained checkpoint" below for
its exact path and what's still needed to actually ship it.

**Known pitfall #2: Ultralytics doubles the project path on this machine.**
Passing `--project runs/pose --name <run>` (the defaults) does not produce
`runs/pose/<run>/weights/best.pt` as you'd expect — it lands one level
deeper, at `runs/pose/runs/pose/<run>/weights/best.pt`. This has been true
since at least this project's very first training run and just meant
manually hunting for the real path each time. `train_cube_pose_8pt.py`'s
`train()` no longer reconstructs the expected path itself for this reason —
it reads `model.trainer.save_dir` back from Ultralytics after training
completes, which is always correct regardless of this quirk. If you ever
invoke Ultralytics directly (bypassing this script), expect the doubled path.

Run it from `rubik_training/` inside the project venv:

```powershell
.\venv\Scripts\python.exe train_cube_pose_8pt.py --prepare --device 0
```

That command:

- merges the corrected CVAT COCO keypoints exports from `real_keypoints/` and `keypoints2/`
- rebuilds the YOLO pose dataset at `pose_dataset_combined_cvat_8pt/`
- trains the 8-keypoint pose model at `runs/pose/<project>/<name>/weights/best.pt`

If you've already run `--prepare` once and just want to retrain (e.g. after adding
more CVAT labels), drop `--prepare` and rerun the same command — it reuses the
existing merged dataset.

The currently **deployed** run (what the app ships from today) is
`runs/pose/cube_corners_8pt_cvat_v4/` — trained on the contaminated dataset,
see the pitfall above. The latest **trained-but-not-yet-deployed** run is
`runs/pose/runs/pose/cube_corners_8pt_cvat_v5/` (clean data, doubled path —
see pitfall #2 above), which still needs the Colab export step below before
it can replace v4 in the app. Older runs were archived to `old_attempts/runs/`
— see below.

### Deploying a trained checkpoint to the app

The Flutter app loads a **TFLite** model
(`solve_my_cube/assets/models/cube_pose_8pt.tflite`) via the `tflite_flutter`
plugin, with the Android GPU delegate enabled automatically when available
(falls back to CPU/XNNPACK otherwise). Ultralytics' TFLite exporter only runs
on Linux x86 or macOS — it hard-fails on Windows — so that step has to happen
somewhere else. **This is the one step in the whole pipeline that can't be
automated/run locally — it always needs a manual Colab pass:**

1. Open [colab_export_tflite.py](colab_export_tflite.py) — it has the exact
   cells to paste into a Google Colab notebook (free, no install).
2. Upload your trained checkpoint — right now that's
   `runs/pose/runs/pose/cube_corners_8pt_cvat_v5/weights/best.pt` — when prompted.
3. It downloads `cube_pose_8pt.tflite`.
4. Copy that file to `solve_my_cube/assets/models/cube_pose_8pt.tflite`
   (replacing the existing one), then:

```powershell
cd ..\solve_my_cube
flutter pub get
flutter run
```

The export uses `--mobile-imgsz` (320 by default, independent from training's
640) — a full 640px forward pass is too slow for real-time CPU/GPU inference
on a phone. This must match `RubikDetector.inputSize` in
`detector_service.dart`; both are commented pointing at each other.

`train_cube_pose_8pt.py --export-pytorch` / `--export-only` can also produce a
local PyTorch `.ptl`/`.torchscript` export into `rubik_training/exported/` (a
convenience artifact, e.g. for testing the decode logic in Python) — but that
is **not** what the app loads; the app loads the TFLite export above.

Note on dataset size: real-world photos/frames are still small in number for
training a detector from scratch. The script fine-tunes from COCO-pretrained
`yolov8n-pose.pt` with fairly heavy augmentation to compensate, but the
biggest lever for accuracy here is still adding more of your own labeled
photos/frames (varied lighting, backgrounds, angles) rather than tuning
hyperparameters.

### Adding more training data from video

Recording yourself slowly moving/rotating the cube is a much faster way to
get diverse, labelable frames than taking individual photos.

**1. Record 2-4 short clips (30-90s each)** into `videos_to_train_on/`. Vary
these between clips — this matters more than clip length:
- Background and surface (not just your desk — different rooms, different
  lighting).
- Distance from camera and how much of the frame the cube fills.
- Angle: include steep/shallow views, not just eye-level.
- Partial occlusion: a hand partly covering the cube, cube near the frame edge.

Slow, deliberate motion beats fast motion — fast motion just produces
motion-blurred frames that get filtered out below anyway.

**2. Extract frames:**

```powershell
.\venv\Scripts\python.exe extract_video_frames.py --video clip1.mp4 --video clip2.mp4 --fps 2 --max-frames 250
```

This samples at ~2 frames/second (avoids near-duplicate consecutive frames),
drops blurry frames automatically (variance-of-Laplacian sharpness check —
tune with `--blur-threshold` if too many/few get kept), and writes JPEGs to
`video_frames/`. Aim for a few hundred kept frames total — more than that
gets slow to hand-label for limited extra benefit.

**2b. (Optional) Thin remaining near-duplicates:**

```powershell
.\venv\Scripts\python.exe dedupe_similar_frames.py --frames-dir video_frames
```

Groups frames by source-clip prefix and moves near-duplicates (compared
against the last *kept* frame in each group, so slow motion is preserved) into
`video_frames/near_duplicates/`, keeping the main folder lean for CVAT.

**3. (Optional but recommended) Pre-label the frames with the current model**,
so CVAT opens with boxes/corners already roughly in place and labeling
becomes "nudge into position" instead of "draw from scratch":

```powershell
.\venv\Scripts\python.exe pseudo_label_real_cube_images.py --model runs\pose\cube_corners_8pt_cvat_v4\weights\best.pt --source video_frames --output video_pseudo_labels --flat --split train
.\venv\Scripts\python.exe yolo_pose_to_coco_keypoints.py --images-dir video_pseudo_labels\images\train --labels-dir video_pseudo_labels\labels\train --output-json video_pseudo_labels\pseudo_coco.json
```

`--model` is whatever checkpoint the app currently ships from (see
`runs/pose/cube_corners_8pt_cvat_v4/weights/best.pt`). `--flat` tells the
pseudo-labeler to read `video_frames/` directly instead of expecting a
`train/val` split. This only pseudo-labels frames the model actually detects
*something* in — frames it misses entirely still need to be labeled from
scratch in CVAT.

**4. Label/correct in CVAT.** Create a new task from `video_frames/`, using the
same label scheme as before (`cube` bbox + `cube_corners` with 8 points in the
same kp0-kp7 order, visibility 2=visible/1=occluded/0=missing). If you ran
step 3, upload `video_pseudo_labels\pseudo_coco.json` via CVAT's "Upload
annotations" action on the task (format **COCO Keypoints 1.0**) before
labeling — this pre-fills boxes/corners for review instead of you placing
every point by hand; you're now just correcting wrong ones and adding the
frames it missed. If CVAT's frames came from continuous video (task type
"video," not "images"), its track interpolation can propagate corner
positions between a subset of hand-labeled keyframes too, cutting labeling
effort further — worth it if consecutive frames have small motion. When done,
export as **COCO Keypoints 1.0**, same as the existing datasets.

**4b. (Optional) QA the labels before training.** Two helper scripts catch
common CVAT labeling mistakes on any COCO-keypoints export:

```powershell
.\venv\Scripts\python.exe check_keypoint_label_consistency.py --coco-json <export.json>
.\venv\Scripts\python.exe visualize_keypoint_labels.py --coco-json <export.json> --images-root <images_folder>
```

`check_keypoint_label_consistency.py` flags self-intersecting ("bowtie")
corner quads — a projective-geometry impossibility that means two corner
labels got swapped on that image. `visualize_keypoint_labels.py` renders a
contact sheet of the labeled skeletons so you can eyeball a batch at once.

**5. Train on the combined data** without touching any code:

```powershell
.\venv\Scripts\python.exe train_cube_pose_8pt.py --prepare --device 0 ^
  --extra-json video_keypoints\annotations\person_keypoints_default.json ^
  --extra-images video_frames
```

`--extra-json`/`--extra-images` are repeatable if you label more batches
later — each pair just gets merged in alongside `real_keypoints/` and
`keypoints2/`. The currently-merged extra batch lives at `video_coco/`.

## SolvePnP Runtime Hook

The app calls a platform channel for pose angles:

- Channel: `solve_my_cube/pnp`
- Method: `solvePnP`
- Input map keys:
	- `objectPoints`: `List<List<double>>` (Nx3)
	- `imagePoints`: `List<List<double>>` (Nx2, pixels)
	- `imageWidth`: `int`
	- `imageHeight`: `int`
- Expected output map keys:
	- `roll`: `double` (radians)
	- `pitch`: `double` (radians)
	- `yaw`: `double` (radians)

Current behavior if native method is not implemented:

- App uses a fallback 2D orientation estimate and temporal smoothing.
- Debug text shows `native` or `fallback` source.

## Folder organization

### Active pipeline (root)

Scripts, in pipeline order:

- `extract_video_frames.py` — video clips → labelable JPEG frames
- `dedupe_similar_frames.py` — thins near-duplicate frames before CVAT
- `pseudo_label_real_cube_images.py` — pre-labels frames with the current model
- `yolo_pose_to_coco_keypoints.py` — converts those pseudo-labels to a COCO JSON for CVAT upload
- `check_keypoint_label_consistency.py` / `visualize_keypoint_labels.py` — QA on any CVAT COCO-keypoints export
- `merge_coco_keypoints_datasets.py` / `coco_keypoints_to_yolo_pose.py` — called internally by `train_cube_pose_8pt.py --prepare`
- `train_cube_pose_8pt.py` — trains + can export the model
- `colab_export_tflite.py` — Colab notebook cells to produce the TFLite the app actually loads

Data (in `rubik_training/`, working pipeline state):

- `videos_to_train_on/` — raw source clips
- `video_frames/` — extracted frames (`near_duplicates/` = filtered-out subset)
- `runs/pose/cube_corners_8pt_cvat_v4/` — latest trained run (weights at `weights/best.pt`)
- `exported/` — local TFLite/PyTorch export artifacts
- `yolov8n-pose.pt` — base COCO-pretrained checkpoint the training script fine-tunes from

Data (in `../shared_datasets/`, shared with `rubik_training_cpp/`):

- `homemade_dataset/`, `detect_dataset_final/pseudo_labels/` — raw image sources for `real_keypoints/` and `keypoints2/` respectively
- `real_keypoints/`, `keypoints2/`, `video_coco/` — the three CVAT COCO-keypoints label sets that get merged (`video_coco/`'s images stay in `rubik_training/video_frames/` — an actively-growing pipeline workspace, not archived dataset data)
- `combined_cvat_keypoints/` — merged COCO output (intermediate)
- `pose_dataset_combined_cvat_8pt/` — final merged YOLO-pose dataset used for training

### `old_attempts/`

Everything not connected to the model the app currently loads: earlier
two-stage detector+heatmap architecture, earlier 8pt-training script
iterations, the Kaggle pseudo-label experiment and its dataset, the OBB and
classification experiments, superseded training runs (`old_attempts/runs/`),
and old base weights (`yolo26n.pt`, `yolo26n-pose.pt`, `yolov8n-obb.pt`) only
those scripts used. Kept for reference, not part of the active workflow —
nothing in here is needed to retrain or redeploy the current model.

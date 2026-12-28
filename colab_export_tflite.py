# Run this in Google Colab (colab.research.google.com) - free, no install needed.
# Ultralytics' TFLite/LiteRT export only works on Linux x86 or macOS, not Windows,
# so this step has to happen somewhere else. Colab is a free Linux VM in the browser.
# (WSL on Windows also works: there you can run export_tflite.py directly.)
#
# Steps:
#   1. Go to https://colab.research.google.com, create a new notebook.
#   2. Paste each of the blocks below into separate cells (or all into one), run in order.
#   3. When prompted, upload your trained checkpoint and, optionally, its args.yaml and
#      sticker_report_*.json so they are recorded in model_contract.json:
#      rubik_training/runs/pose/runs/pose/<name>/weights/best.pt  (the training script
#      prints the exact path; Ultralytics doubles "runs/pose" on Windows, see
#      README_TRAINING.md "Known pitfall #2").
#   4. The last cell downloads cube_pose_8pt.tflite and model_contract.json.
#   5. Copy both to solve_my_cube/assets/models/ (replacing the existing model).
#
# Shipped today: cube_corners_8pt_cvat_v7 (exported 2026-08-31, float32, 320 px).
# Ultralytics >= 8.4.83 exports LiteRT and no longer offers FP16. The cell below
# keeps float32 (what ships today). --precision w8a32 gives INT8 weights at about a
# quarter of the size; compare its sticker-hit numbers first (see export_tflite.py).

# --- Cell 1: install + get the export script ---
# !pip install -q ultralytics
# !git clone -q https://github.com/Jakov-Markic/rubik_training
# %cd rubik_training

# --- Cell 2: upload best.pt (and optionally args.yaml / sticker_report_*.json) ---
# from google.colab import files
# import os, shutil
# os.makedirs("upload_run/weights", exist_ok=True)
# for name in files.upload():
#     dst = "upload_run/weights/best.pt" if name.endswith(".pt") else f"upload_run/{name}"
#     shutil.move(name, dst)

# --- Cell 3: export to TFLite (float32, 320 px) + write model_contract.json ---
# !python export_tflite.py --weights upload_run/weights/best.pt --imgsz 320 --precision fp32 --out-dir exported --run-name cube_corners_8pt_cvat_v8

# --- Cell 4: download ---
# files.download("exported/cube_pose_8pt.tflite")
# files.download("exported/model_contract.json")

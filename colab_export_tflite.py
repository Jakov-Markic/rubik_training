# Run this in Google Colab (colab.research.google.com) - free, no install needed.
# Ultralytics' TFLite/LiteRT export only works on Linux x86 or macOS, not Windows,
# so this step has to happen somewhere else. Colab is a free Linux VM in the browser.
#
# Steps:
#   1. Go to https://colab.research.google.com, create a new notebook.
#   2. Paste each of the blocks below into separate cells (or all into one), run in order.
#   3. When prompted, upload your trained checkpoint:
#      rubik_training/runs/pose/<project>/<name>/weights/best.pt
#      (currently: rubik_training/runs/pose/runs/pose/cube_corners_8pt_cvat_v7/weights/best.pt
#      - see the "Known pitfall #2" note in README_TRAINING.md for why it's nested twice)
#   4. The last cell downloads cube_pose_8pt.tflite to your computer's Downloads folder.
#   5. Copy that file to: solve_my_cube/assets/models/cube_pose_8pt.tflite
#      (replacing the existing one) - that's the file the Flutter app actually loads.

# --- Cell 1: install ---
# !pip install -q ultralytics

# --- Cell 2: upload your best.pt checkpoint ---
# from google.colab import files
# uploaded = files.upload()  # choose best.pt from the file picker
# import os
# weights_path = next(iter(uploaded.keys()))
# print("Using checkpoint:", weights_path)

# --- Cell 3: export to TFLite (float32, single-class 8-keypoint pose) ---
# from ultralytics import YOLO
# model = YOLO(weights_path)
# exported = model.export(format="tflite", imgsz=320, nms=False, half=False)
# print("Exported:", exported)

# --- Cell 4: rename + download ---
# import shutil
# shutil.copy(exported, "cube_pose_8pt.tflite")
# files.download("cube_pose_8pt.tflite")

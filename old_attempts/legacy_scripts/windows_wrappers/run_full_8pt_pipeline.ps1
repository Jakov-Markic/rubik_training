param(
    [string]$PythonExe = "c:/Users/User/Desktop/SolveMeCube/rubik_training/venv/Scripts/python.exe",
    [string]$SeedModel = "c:/Users/User/Desktop/SolveMeCube/rubik_training/runs/pose/runs/pose/seed_8pt_homemade/weights/best.pt",
    [switch]$IncludeKaggle
)

$root = "c:/Users/User/Desktop/SolveMeCube/rubik_training"

# 1) Merge corrected CVAT COCO datasets (real_life + real_cube).
& $PythonExe "$root/merge_coco_keypoints_datasets.py" `
  --input-json "$root/real_keypoints/annotations/person_keypoints_default.json" `
  --images-root "$root/homemade_dataset" `
  --dataset-tag real_life `
  --input-json "$root/keypoints2/annotations/person_keypoints_default.json" `
  --images-root "$root/detect_dataset_final/pseudo_labels/images/train" `
  --dataset-tag real_cube `
  --output-root "$root/combined_cvat_keypoints" `
  --cube-label cube `
  --keypoint-label cube_corners
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($IncludeKaggle) {
  # 2) Pseudo-label Kaggle images into COCO keypoints.
  & $PythonExe "$root/pseudo_label_kaggle_to_coco.py" `
    --model "$SeedModel" `
    --images-root "$root/rubiks_cube_data" `
    --output-json "$root/kaggle_pseudo/annotations/kaggle_keypoints_pseudo.json" `
    --output-images "$root/kaggle_pseudo/images/all" `
    --imgsz 640 `
    --conf 0.20 `
    --kp-conf 0.25 `
    --num-keypoints 8
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

  # 3) Merge CVAT-corrected + Kaggle pseudo-labeled COCO.
  & $PythonExe "$root/merge_coco_keypoints_datasets.py" `
    --input-json "$root/combined_cvat_keypoints/annotations/merged_keypoints.json" `
    --images-root "$root/combined_cvat_keypoints/images/all" `
    --dataset-tag cvat_merged `
    --input-json "$root/kaggle_pseudo/annotations/kaggle_keypoints_pseudo.json" `
    --images-root "$root/kaggle_pseudo/images/all" `
    --dataset-tag kaggle `
    --output-root "$root/combined_cvat_kaggle_keypoints" `
    --cube-label cube `
    --keypoint-label cube_corners
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

  # 4) Convert merged-with-Kaggle COCO to YOLO pose.
  & $PythonExe "$root/coco_keypoints_to_yolo_pose.py" `
    --coco-json "$root/combined_cvat_kaggle_keypoints/annotations/merged_keypoints.json" `
    --images-root "$root/combined_cvat_kaggle_keypoints/images/all" `
    --output-root "$root/pose_dataset_combined_cvat_kaggle_8pt" `
    --keypoint-label cube_corners `
    --num-keypoints 8 `
    --train-ratio 0.9 `
    --seed 42
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

  # 5) Train final model on CVAT + Kaggle pseudo labels.
  & $PythonExe "$root/train_pose_8pt_final.py" `
    --data "$root/pose_dataset_combined_cvat_kaggle_8pt/data.yaml" `
    --model yolov8n-pose.pt `
    --epochs 140 `
    --imgsz 640 `
    --batch 16 `
    --device 0 `
    --project runs/pose `
    --name cube_corners_8pt_cvat_plus_kaggle
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
else {
  # 2) Convert merged CVAT-only COCO to YOLO pose.
  & $PythonExe "$root/coco_keypoints_to_yolo_pose.py" `
    --coco-json "$root/combined_cvat_keypoints/annotations/merged_keypoints.json" `
    --images-root "$root/combined_cvat_keypoints/images/all" `
    --output-root "$root/pose_dataset_combined_cvat_8pt" `
    --keypoint-label cube_corners `
    --num-keypoints 8 `
    --train-ratio 0.9 `
    --seed 42
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

  # 3) Train final model on corrected CVAT data only.
  & $PythonExe "$root/train_pose_8pt_final.py" `
    --data "$root/pose_dataset_combined_cvat_8pt/data.yaml" `
    --model yolov8n-pose.pt `
    --epochs 140 `
    --imgsz 640 `
    --batch 16 `
    --device 0 `
    --project runs/pose `
    --name cube_corners_8pt_cvat_only
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Pipeline finished successfully."

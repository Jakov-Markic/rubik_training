from ultralytics import YOLO

model = YOLO('runs/detect/rubiks_cube_yolo26/weights/last.pt')
model.train(
    data='detect_dataset/data.yaml',
    epochs=40,            # total epochs you want (not additional)
    imgsz=640,
    batch=16,
    name='rubiks_cube_yolo26',
    device='0',           # or 'cpu' or '0,1' etc.
    resume=True,
    workers=0
)
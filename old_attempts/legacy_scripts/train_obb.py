# train_obb.py
from ultralytics import YOLO
import torch
import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()
    
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    # Load YOLOv8 OBB nano model
    model = YOLO('yolov8n-obb.pt')
    
    # Train with workers=0 to avoid multiprocessing issues on Windows
    results = model.train(
        data='obb_dataset/data.yaml',
        epochs=50,
        imgsz=640,
        batch=8,
        name='rubiks_cube_obb',
        device=0,
        patience=10,
        pretrained=True,
        workers=0,  # Fix for Windows multiprocessing
        verbose=True
    )
    
    print("\nTraining complete!")
    print(f"Best model saved at: runs/obb/rubiks_cube_obb/weights/best.pt")
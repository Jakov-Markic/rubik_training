from ultralytics import YOLO
import torch
import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()

    print(f"CUDA available: {torch.cuda.is_available()}")

    model = YOLO('yolo26n.pt')

    results = model.train(
        data='classification_dataset/data.yaml',
        task='classify',
        epochs=35,
        imgsz=640,
        batch=16,
        name='rubiks_cube_yolo26_classify',
        device=0,
        patience=10,
        pretrained=True,
        workers=0,
        verbose=True,
    )

    print('\nTraining complete!')
    print(f"Best model saved at: runs/classify/rubiks_cube_yolo26_classify/weights/best.pt")

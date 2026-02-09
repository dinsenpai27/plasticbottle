from ultralytics import YOLO
import multiprocessing

# Load pretrained YOLOv8
def main():
    model = YOLO("yolov8n.pt")

    # Train model
    model.train(
        data="data.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        name="paper_yolo"
    )

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()

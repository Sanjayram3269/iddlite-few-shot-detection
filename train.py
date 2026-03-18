from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="data.yml",
    epochs=5,
    imgsz=640
)
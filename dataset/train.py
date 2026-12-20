from pathlib import Path

from ultralytics import YOLO

model = YOLO("yolo11n.pt")
data_set = Path("data.yaml")

model.train(
    data=str(data_set),
    epochs=30,
    imgsz=1000,
    batch=1,
    device="cpu",
    workers=0,
    project="17 object detection",
    name = "test_train_yolo"
)
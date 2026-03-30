import ultralytics
from ultralytics import YOLO
import argparse


def data_in()-> argparse.Namespace:
    parser = argparse.ArgumentParser(description="data.yaml input")
    parser.add_argument(
        "--data_path",
        required=True,
        help="Path to the data.yaml file for model training.",
        type=str
    )
    return parser.parse_args()


if __name__ == "__main__":

    args = data_in()
    ultralytics.checks()

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=args.data_path,
        device=0,
        imgsz=640,
        epochs=150,
        batch=0.7,
        patience=10,
        optimizer="AdamW",
        dropout=0.3,
        amp=False
    )
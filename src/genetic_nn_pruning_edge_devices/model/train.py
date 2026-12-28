import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    model = YOLO("models/yolo26n-seg.pt")

    model.train(
        data="datasets/bdd100k_yolo",
        epochs=6,
        warmup_epochs=1,
        batch=8,
        device="cuda",
        workers=1,
    )

    Path("models").mkdir(exist_ok=True)
    shutil.copy2(model.trainer.best, "models/model.pt")


if __name__ == "__main__":
    main()

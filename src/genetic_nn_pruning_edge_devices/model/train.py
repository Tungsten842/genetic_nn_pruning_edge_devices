import shutil
from pathlib import Path

from torch.accelerator import current_accelerator
from ultralytics import YOLO


def main():
    model = YOLO("models/yolo26n-seg.pt")

    model.train(
        data="datasets/bdd100k_yolo",
        epochs=20,
        warmup_epochs=2,
        batch=8,
        device=current_accelerator(),
        workers=1,
    )

    Path("models").mkdir(exist_ok=True)
    shutil.copy2(model.trainer.best, "models/model.pt")


if __name__ == "__main__":
    main()

from torch.accelerator import current_accelerator
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.torch_utils import select_device


class Validator:
    def __init__(self):
        self.validator = SegmentationValidator(
            args={
                "task": "segment",
                "mode": "val",
                "rect": True,
                "data": "datasets/bdd100k_yolo",
                "split": "val",
                "device": current_accelerator(),
                "batch": 16,
                "quantize": 16,
                "workers": 2,
                "plots": False,
                "verbose": False,
            }
        )
        self.validator.device = select_device(self.validator.args.device)
        self.validator.data = check_det_dataset(self.validator.args.data)
        self.validator.stride = 32
        self.validator.dataloader = self.validator.get_dataloader(
            self.validator.data.get(self.validator.args.split),
            self.validator.args.batch,
        )

    def evaluate(self, model):
        self.validator.callbacks = model.callbacks
        self.validator(model=model.model)
        return self.validator.metrics


if __name__ == "__main__":
    from ultralytics import YOLO

    model = YOLO("models/model.pt")
    validator = Validator()
    validator.evaluate(model)

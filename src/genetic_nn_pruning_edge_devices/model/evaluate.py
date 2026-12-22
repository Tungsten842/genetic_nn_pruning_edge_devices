def evaluate(model):
    metrics = model.val(
        data="datasets/bdd100k_yolo",
        split="val",
        device="cuda",
        batch=16,
        quantize=16,
        workers=2,
        plots=False,
        verbose=False,
    )
    return metrics


if __name__ == "__main__":
    from ultralytics import YOLO

    model = YOLO("models/model.pt")
    evaluate(model)

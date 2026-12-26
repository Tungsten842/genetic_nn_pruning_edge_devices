import json
from pathlib import Path

import supervisely as sly
import yaml
from ultralytics.data.split import autosplit


def main():
    # The rectangles repeat objects that already have a polygon
    for p in Path("datasets/bdd100k:-images-10k").glob("*/ann/*.json"):
        ann = json.loads(p.read_text())
        ann["objects"] = [o for o in ann["objects"] if o["geometryType"] != "rectangle"]
        p.write_text(json.dumps(ann))

    sly.Project.remove_items_without_objects(
        "datasets/bdd100k:-images-10k", inplace=True
    )

    sly.Project("datasets/bdd100k:-images-10k", sly.OpenMode.READ).to_yolo(
        "datasets/bdd100k_yolo", task_type="segment"
    )

    autosplit("datasets/bdd100k_yolo/images/train", weights=(0.820, 0.03, 0.15))

    y = "datasets/bdd100k_yolo/data_config.yaml"

    with open(y) as f:
        cfg = yaml.safe_load(f)

    cfg.update(
        train="images/autosplit_train.txt",
        val="images/autosplit_val.txt",
        test="images/autosplit_test.txt",
    )

    with open(y, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


if __name__ == "__main__":
    main()

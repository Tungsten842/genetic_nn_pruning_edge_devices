import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score

from genetic_nn_pruning_edge_devices.latency.tree import FEATURES, TREE


# trains the tree on the models measured by benchmark.py and saves it
def main():
    log = Path("runs/latency/latency.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    x = np.array([[row[name] for name in FEATURES] for row in rows])
    y = np.array([row["latency_ms"] for row in rows])

    # by default each leaf has at least 20 models, too many when they are only 100
    tree = LGBMRegressor(min_child_samples=5, verbose=-1)
    # mean error in % on the models left out of the training
    scoring = "neg_mean_absolute_percentage_error"
    scores = cross_val_score(tree, x, y, cv=5, scoring=scoring)
    print(f"mean error: {-scores.mean() * 100:.2f}%")

    tree.fit(x, y, feature_name=FEATURES)
    Path(TREE).parent.mkdir(exist_ok=True)
    tree.booster_.save_model(TREE)


if __name__ == "__main__":
    main()

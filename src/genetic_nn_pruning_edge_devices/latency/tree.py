import numpy as np
from lightgbm import Booster

from genetic_nn_pruning_edge_devices.latency.features import features

TREE = "models/latency_tree.txt"
FEATURES = [
    "gflops",
    "params",
    "activation_volume",
    "memory_access_cost",
    "arithmetic_intensity",
    "mean_keep_ratio",
    "std_keep_ratio",
    "flops_1x1",
    "params_1x1",
    "flops_3x3",
    "params_3x3",
    "flops_stride_8",
    "flops_stride_16",
    "flops_stride_32",
    "activation_volume_stride_8",
    "proto_head_flops",
    "backbone_flops_ratio",
    "neck_flops_ratio",
]


# estimates the time on the Jetson with the tree saved by train.py
class LatencyTree:
    def __init__(self):
        self.tree = Booster(model_file=TREE)

    def predict(self, model, chromosome, full):
        row = features(model, chromosome, full)
        return float(self.tree.predict(np.array([[row[name] for name in FEATURES]]))[0])

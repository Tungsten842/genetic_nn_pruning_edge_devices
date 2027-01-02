import json
from pathlib import Path

import numpy as np
import tensorrt
import torch
from scipy.stats import qmc
from ultralytics import YOLO

from genetic_nn_pruning_edge_devices.latency.features import IMAGE_SIZE, features
from genetic_nn_pruning_edge_devices.model.prune import Pruner

COMPILE_LEVEL = 2
create_config = tensorrt.Builder.create_builder_config


# ultralytics has no option for the compile level of TensorRT (its default is 3)
def create_builder_config(self):
    config = create_config(self)
    config.builder_optimization_level = COMPILE_LEVEL
    return config


tensorrt.Builder.create_builder_config = create_builder_config


def sample_chromosomes(sizes, count, seed=0):
    points = qmc.LatinHypercube(len(sizes) + 1, seed=seed).random(count)
    # the first column is how much the whole model is cut: without it the 76 genes
    # average out and all the models get almost the same size
    shares = np.clip(points[:, :1] + (points[:, 1:] - 0.5) * 0.5, 0, 1)
    # each attention block (size 1) is removed in half of the models, small or big
    shares = np.where(np.array(sizes) == 1, points[:, 1:], shares)
    return [
        [
            round(s) if n == 1 else min(n, max(8, round(n * s / 8) * 8))
            for n, s in zip(sizes, row)
        ]
        for row in shares.tolist()
    ]


class LatencyBenchmark:
    def __init__(self):
        # the time depends on how many channels are left, not on which ones: the
        # Taylor scores are not needed, and they don't fit in the memory of the Jetson
        self.pruner = Pruner(batches=0)
        self.log = Path("runs/latency/latency.jsonl")

    # measures the uncut model and count pruned ones, skipping those already done
    def run(self, count):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        done = [json.loads(line)["chromosome"] for line in lines]
        full = self.pruner.max_channels()

        for i, chromosome in enumerate([full] + sample_chromosomes(full, count)):
            if chromosome not in done:
                row = self._add_row(chromosome, full)
                size, time = row["gflops"], row["latency_ms"]
                print(f"{i}/{count}: {size:.2f} GFLOPs {time:.2f} ms")

    def _add_row(self, chromosome, full):
        model = self.pruner.prune(chromosome)
        row = dict(chromosome=chromosome, **features(model, chromosome, full))
        times = self._measure(model)

        row.update(
            latency_ms=float(np.median(times)),
            p95=float(np.percentile(times, 95)),
            mean=float(np.mean(times)),
            std=float(np.std(times)),
            times=[round(t, 4) for t in times],
            gpu=torch.cuda.get_device_name(),
            tensorrt=tensorrt.__version__,
            compile_level=COMPILE_LEVEL,
            image_size=IMAGE_SIZE,
        )
        with open(self.log, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    # exports the model to TensorRT and returns the inference times in ms
    def _measure(self, model):
        engine = Path(
            model.export(
                format="engine", imgsz=IMAGE_SIZE, quantize=16, batch=1, device=0
            )
        )
        runner = YOLO(engine, task="segment")
        image = np.full((*IMAGE_SIZE, 3), 114, np.uint8)
        runner(image, device=0, verbose=False)  # loads the model
        assert runner.predictor.device.type == "cuda", "the model is running on the CPU"

        # the predictor waits for the GPU before and after the inference
        times = [
            runner(image, device=0, verbose=False)[0].speed["inference"]
            for _ in range(350)
        ][50:]  # the first ones are the warmup

        for suffix in (".engine", ".onnx", ".fp16.onnx"):  # nothing is kept
            engine.with_suffix(suffix).unlink(missing_ok=True)
        return times


def main():
    LatencyBenchmark().run(100)


if __name__ == "__main__":
    main()

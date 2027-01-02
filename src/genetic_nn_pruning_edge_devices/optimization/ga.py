import os

os.environ["SYCL_CACHE_PERSISTENT"] = "1"
os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "65536"

from functools import partial

import numpy as np
import optuna
from optuna.samplers.nsgaii import UniformCrossover
from optuna_dashboard import save_plotly_graph_object

from genetic_nn_pruning_edge_devices.latency.tree import LatencyTree
from genetic_nn_pruning_edge_devices.model.evaluate import Validator
from genetic_nn_pruning_edge_devices.model.prune import Pruner

N_ANCHORS = 10


def build_layer_choices(max_channels, minimum_size=32, step=32):
    all_choices = []
    for n in max_channels:
        if n == 1:  # an attention block: removed or kept
            all_choices.append([0, 1])
            continue
        min_ch = min(n, minimum_size)
        choices = list(range(min_ch, n, step))
        if not choices or choices[-1] != n:
            choices.append(n)
        all_choices.append(choices)
    return all_choices


def enqueue_baseline(study, layer_choices, min_ratio=0.6, max_ratio=1.0):
    rng = np.random.default_rng(42)

    # Add full model first
    max_indices = [len(choices) - 1 for choices in layer_choices]

    full_model_params = {str(i): max_idx for i, max_idx in enumerate(max_indices)}
    study.enqueue_trial(full_model_params)

    # Add pruned version with increasing mean pruning ratio
    for r in np.linspace(max_ratio, min_ratio, N_ANCHORS)[1:]:
        trial_params = {}
        for i, max_idx in enumerate(max_indices):
            trial_params[str(i)] = int(rng.binomial(max_idx, r))

        study.enqueue_trial(trial_params)


def main():
    latency_tree = LatencyTree()
    pruner = Pruner()
    max_channels = pruner.max_channels()
    print(max_channels)

    layer_choices = build_layer_choices(max_channels)

    def objective(validator, trial):
        if trial.number < N_ANCHORS:
            trial.storage.set_trial_system_attr(
                trial._trial_id, "NSGAIISampler:generation", 0
            )
        chromosome = []
        for i, choices in enumerate(layer_choices):
            idx = trial.suggest_int(str(i), 0, len(choices) - 1)
            gene = choices[idx]

            trial.set_user_attr(f"channels_{i}", gene)

            chromosome.append(gene)

        pruned = pruner.prune(chromosome)
        latency = latency_tree.predict(pruned, chromosome, max_channels)
        metrics = validator.evaluate(pruned)
        map = metrics.seg.map

        return map, latency

    crossover = UniformCrossover(0.1)
    sampler = optuna.samplers.NSGAIISampler(
        population_size=N_ANCHORS,
        mutation_prob=0.06,
        crossover_prob=0.2,
        crossover=crossover,
    )

    study = optuna.create_study(
        storage="sqlite:///optuna_study.db",
        sampler=sampler,
        directions=["maximize", "minimize"],
    )
    study.set_metric_names(["mAP50-95", "latency_ms"])

    validator = Validator()
    objective = partial(objective, validator)

    enqueue_baseline(study, layer_choices)

    REFERENCE_POINT = [0.0, 5.0]

    def hv_callback(study, trial):
        fig = optuna.visualization.plot_hypervolume_history(study, REFERENCE_POINT)
        save_plotly_graph_object(study, fig, graph_object_id="hv_history")

    study.optimize(objective, n_trials=100, callbacks=[hv_callback])


if __name__ == "__main__":
    main()

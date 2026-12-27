from functools import partial

import numpy as np
import optuna
from optuna.samplers.nsgaii import UniformCrossover

from genetic_nn_pruning_edge_devices.model.evaluate import Validator
from genetic_nn_pruning_edge_devices.model.prune import Pruner

N_ANCHORS = 5


def build_layer_choices(max_channels, minimum_size=32, step=32):
    all_choices = []
    for n in max_channels:
        min_ch = min(n, minimum_size)
        choices = list(range(min_ch, n, step))
        if not choices or choices[-1] != n:
            choices.append(n)
        all_choices.append(choices)
    return all_choices


def enqueue_baseline(
    study, layer_choices, n_anchors=N_ANCHORS, min_ratio=0.6, max_ratio=1.0
):
    ratios = np.linspace(max_ratio, min_ratio, n_anchors)

    for r in ratios:
        trial_params = {}
        for i, choices in enumerate(layer_choices):
            idx = round(r * (len(choices) - 1))
            trial_params[str(i)] = idx

        study.enqueue_trial(trial_params)


def main():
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
        metrics = validator.evaluate(pruned)
        map = metrics.seg.map
        inference_time = metrics.speed["inference"]

        return map, inference_time

    crossover = UniformCrossover(0.1)
    sampler = optuna.samplers.NSGAIISampler(
        population_size=5, mutation_prob=0.03, crossover_prob=0.2, crossover=crossover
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

    study.optimize(objective, n_trials=100)


if __name__ == "__main__":
    main()

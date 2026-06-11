from __future__ import annotations

from copy import deepcopy

import numpy as np

from stat_paper.config import EvaluationConfig, MethodConfig
from stat_paper.data import DatasetSplit


def resolve_budgets(config: EvaluationConfig, dataset: DatasetSplit) -> list[float]:
    if config.budgets:
        return [float(x) for x in config.budgets]
    strategy = config.budget_strategy or {}
    mode = strategy.get("mode", "relative_cost_ate")
    if mode != "relative_cost_ate":
        raise ValueError(f"Unsupported budget strategy: {mode}")
    fractions = [float(x) for x in strategy["fractions"]]
    scale = estimate_cost_ate_scale(dataset)
    return [round(scale * frac, 10) for frac in fractions]


def resolve_method_config(config: MethodConfig, dataset: DatasetSplit) -> MethodConfig:
    resolved = deepcopy(config.params)
    if config.name == "direct_ratio" and "eps_strategy" in resolved:
        strategy = resolved.pop("eps_strategy")
        resolved["eps"] = resolve_eps(strategy=strategy, dataset=dataset)
    return MethodConfig(name=config.name, params=resolved)


def resolve_eps(strategy: dict, dataset: DatasetSplit) -> float:
    mode = strategy.get("mode", "relative_cost_ate")
    if mode != "relative_cost_ate":
        raise ValueError(f"Unsupported eps strategy: {mode}")
    fraction = float(strategy["fraction"])
    min_eps = float(strategy.get("min_eps", 1e-6))
    scale = estimate_cost_ate_scale(dataset)
    return max(min_eps, fraction * scale)


def estimate_cost_ate_scale(dataset: DatasetSplit) -> float:
    pseudo_c = (
        dataset.W_train / dataset.p_train
        - (1 - dataset.W_train) / (1 - dataset.p_train)
    ) * dataset.C_train
    scale = float(abs(np.mean(pseudo_c)))
    if scale <= 0:
        raise ValueError("Cost ATE scale must be positive to resolve hyperparameters.")
    return scale

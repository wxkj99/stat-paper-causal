from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from stat_paper.config import MethodConfig, RunConfig
from stat_paper.data import DatasetSplit


def build_experiment_diagnostics(
    *,
    config: RunConfig,
    dataset: DatasetSplit,
    resolved_budgets: list[float],
    resolved_method_configs: list[MethodConfig],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(section: str, metric: str, value: Any) -> None:
        rows.append({"section": section, "metric": metric, "value": _format_value(value)})

    add("data", "dataset_type", config.data.dataset_type)
    add("data", "data_path", str(config.data.path))
    add("data", "split_col", config.data.split_col)
    add("data", "train_value", config.data.train_value)
    add("data", "test_value", config.data.test_value)
    add("data", "outcome_col", config.data.outcome_col)
    add("data", "cost_col", config.data.cost_col)
    add("data", "treatment_col", config.data.treatment_col)
    add("data", "feature_count", len(config.data.feature_cols))
    add("data", "all_feature_count", len(config.data.all_feature_cols))
    add("data", "sample_filter_col", config.data.sample_filter_col or "")

    _add_split_diagnostics(
        add=add,
        section="train",
        n=len(dataset.train),
        W=dataset.W_train,
        Y=dataset.Y_train,
        C=dataset.C_train,
        propensity=dataset.p_train,
        cluster=dataset.cluster_train,
    )
    _add_split_diagnostics(
        add=add,
        section="test",
        n=len(dataset.test),
        W=dataset.W_test,
        Y=dataset.Y_test,
        C=dataset.C_test,
        propensity=dataset.p_test,
        cluster=dataset.cluster_test,
    )

    add("evaluation", "mode", config.evaluation.mode)
    add("evaluation", "budget_targets", resolved_budgets)
    add("evaluation", "budget_count", len(resolved_budgets))
    add(
        "evaluation",
        "cost_ate_scale_train_abs",
        abs(_ipw_ate(W=dataset.W_train, values=dataset.C_train, propensity=dataset.p_train)),
    )
    bootstrap_cfg = config.evaluation.bootstrap or {}
    add("evaluation", "bootstrap_enabled", bool(bootstrap_cfg.get("enabled", False)))
    add("evaluation", "bootstrap_cluster", bool(bootstrap_cfg.get("cluster", False)))
    add("evaluation", "bootstrap_n", bootstrap_cfg.get("n_bootstrap", ""))
    add("evaluation", "bootstrap_alpha", bootstrap_cfg.get("alpha", ""))

    add("propensity", "mode", config.data.propensity.mode)
    add("propensity", "feature_count", len(config.data.propensity.feature_cols))
    add("propensity", "feature_cols", config.data.propensity.feature_cols)

    add("methods", "method_count", len(resolved_method_configs))
    add("methods", "method_names", [method.name for method in resolved_method_configs])
    for method in resolved_method_configs:
        method_section = f"method:{method.name}"
        add(method_section, "feature_count", len(method.params.get("feature_cols", config.data.feature_cols)))
        if "cross_fit_folds" in method.params:
            add(method_section, "cross_fit_folds", method.params["cross_fit_folds"])
        if "eps" in method.params:
            add(method_section, "eps", method.params["eps"])

    return pd.DataFrame(rows)


def _add_split_diagnostics(
    *,
    add,
    section: str,
    n: int,
    W: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray,
    propensity: np.ndarray,
    cluster: np.ndarray | None,
) -> None:
    add(section, "n", int(n))
    add(section, "treatment_rate", float(np.mean(W)))
    add(section, "outcome_mean", float(np.mean(Y)))
    add(section, "cost_mean", float(np.mean(C)))
    add(section, "outcome_diff_in_means", _diff_in_means(W=W, values=Y))
    add(section, "cost_diff_in_means", _diff_in_means(W=W, values=C))
    add(section, "ipw_ate_outcome", _ipw_ate(W=W, values=Y, propensity=propensity))
    add(section, "ipw_ate_cost", _ipw_ate(W=W, values=C, propensity=propensity))
    add(section, "propensity_mean", float(np.mean(propensity)))
    add(section, "propensity_min", float(np.min(propensity)))
    add(section, "propensity_max", float(np.max(propensity)))
    if cluster is not None:
        add(section, "cluster_count", int(pd.Series(cluster).nunique()))


def _diff_in_means(*, W: np.ndarray, values: np.ndarray) -> float:
    treated = values[W == 1]
    control = values[W == 0]
    if len(treated) == 0 or len(control) == 0:
        return float("nan")
    return float(np.mean(treated) - np.mean(control))


def _ipw_ate(*, W: np.ndarray, values: np.ndarray, propensity: np.ndarray) -> float:
    pseudo = (W / propensity - (1 - W) / (1 - propensity)) * values
    return float(np.mean(pseudo))


def _format_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    if isinstance(value, np.ndarray):
        return ",".join(str(item) for item in value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value

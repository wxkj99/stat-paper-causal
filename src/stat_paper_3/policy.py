from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd


@dataclass(slots=True)
class PolicyGrid:
    thresholds: np.ndarray
    child_groups: np.ndarray
    policy_table: pd.DataFrame
    empty_threshold: float
    empty_policy_idx: int
    welfare: np.ndarray
    budget: np.ndarray
    budget_sd: np.ndarray
    budget_se: np.ndarray
    penalized_value: np.ndarray
    sample_rule_idx: int
    modified_rule_idx: int
    tradeoff_rule_idx: int
    modified_critical_value: float


def build_policy_grid(
    *,
    income: np.ndarray,
    child_group: np.ndarray,
    benefit_hat: np.ndarray,
    cost_hat: np.ndarray,
    budget: float,
    modified_alpha: float,
    gaussian_draws: int,
    tradeoff_lambda: float,
    welfare_conversion: float,
    threshold_min: int,
    threshold_max: int,
    threshold_step: int,
    seed: int,
) -> PolicyGrid:
    empty_threshold = float(threshold_min - threshold_step)
    thresholds = np.concatenate(
        [
            np.array([empty_threshold], dtype=float),
            np.arange(threshold_min, threshold_max + threshold_step, threshold_step, dtype=float),
        ]
    )
    child_groups = np.sort(np.unique(child_group)).astype(int)
    n_obs = len(income)
    if n_obs == 0:
        raise ValueError("Policy grid requires at least one observation.")

    benefit_components = []
    budget_components = []
    budget_sq_components = []
    multiplier_components = []
    rng = np.random.default_rng(seed)
    gaussian_weights = rng.standard_normal(size=(gaussian_draws, n_obs))
    gaussian_weight_sums = gaussian_weights.sum(axis=1)

    for group in child_groups:
        group_mask = child_group == group
        income_group = income[group_mask]
        benefit_group = benefit_hat[group_mask]
        cost_group = cost_hat[group_mask]
        order = np.argsort(income_group, kind="mergesort")
        income_sorted = income_group[order]
        benefit_sorted = benefit_group[order]
        cost_sorted = cost_group[order]
        eps_sorted = gaussian_weights[:, group_mask][:, order]

        benefit_cum = np.concatenate([[0.0], np.cumsum(benefit_sorted)])
        cost_cum = np.concatenate([[0.0], np.cumsum(cost_sorted)])
        cost_sq_cum = np.concatenate([[0.0], np.cumsum(cost_sorted ** 2)])
        eps_cost_cum = np.concatenate(
            [np.zeros((gaussian_draws, 1), dtype=float), np.cumsum(eps_sorted * cost_sorted, axis=1)],
            axis=1,
        )
        idx = np.searchsorted(income_sorted, thresholds, side="right")

        benefit_components.append(benefit_cum[idx] / n_obs)
        budget_components.append(cost_cum[idx] / n_obs)
        budget_sq_components.append(cost_sq_cum[idx] / n_obs)
        multiplier_components.append(eps_cost_cum[:, idx])

    policy_rows: list[dict[str, float | int | bool]] = []
    gaussian_mins = np.full(gaussian_draws, np.inf, dtype=float)

    for combo in product(range(len(thresholds)), repeat=len(child_groups)):
        welfare_value = float(sum(benefit_components[g_idx][thr_idx] for g_idx, thr_idx in enumerate(combo)))
        budget_value = float(sum(budget_components[g_idx][thr_idx] for g_idx, thr_idx in enumerate(combo)))
        budget_sq_value = float(sum(budget_sq_components[g_idx][thr_idx] for g_idx, thr_idx in enumerate(combo)))
        budget_var = max(budget_sq_value - budget_value ** 2, 1e-12)
        budget_sd = float(np.sqrt(budget_var))
        penalized_value = float(
            welfare_value - (tradeoff_lambda / welfare_conversion) * max(budget_value - budget, 0.0)
        )

        multiplier_sum = np.zeros(gaussian_draws, dtype=float)
        for g_idx, thr_idx in enumerate(combo):
            multiplier_sum += multiplier_components[g_idx][:, thr_idx]
        standardized_draw = (multiplier_sum - budget_value * gaussian_weight_sums) / (np.sqrt(n_obs) * budget_sd)
        gaussian_mins = np.minimum(gaussian_mins, standardized_draw)

        row: dict[str, float | int | bool] = {
            "policy_id": len(policy_rows),
            "welfare_hat": welfare_value,
            "budget_hat": budget_value,
            "budget_sd": budget_sd,
            "budget_se": budget_sd / np.sqrt(n_obs),
            "tradeoff_value_hat": penalized_value,
            "is_empty_policy": bool(all(thresholds[thr_idx] == empty_threshold for thr_idx in combo)),
        }
        for group, thr_idx in zip(child_groups, combo, strict=True):
            suffix = "2plus" if group == child_groups[-1] and group >= 2 else str(group)
            row[f"threshold_{suffix}"] = float(thresholds[thr_idx])
        policy_rows.append(row)

    critical_value = float(np.quantile(gaussian_mins, modified_alpha))
    policy_table = pd.DataFrame(policy_rows)
    policy_table["modified_budget_bound"] = policy_table["budget_hat"] - critical_value * policy_table["budget_se"]
    policy_table["sample_feasible"] = policy_table["budget_hat"] <= budget
    policy_table["modified_feasible"] = policy_table["modified_budget_bound"] <= budget
    empty_policy_idx = int(policy_table.loc[policy_table["is_empty_policy"]].iloc[0]["policy_id"])
    sample_idx = _select_best(
        policy_table,
        feasibility_col="sample_feasible",
        objective_col="welfare_hat",
        empty_policy_idx=empty_policy_idx,
    )
    modified_idx = _select_best(
        policy_table,
        feasibility_col="modified_feasible",
        objective_col="welfare_hat",
        empty_policy_idx=empty_policy_idx,
    )
    tradeoff_idx = int(policy_table["tradeoff_value_hat"].to_numpy().argmax())

    return PolicyGrid(
        thresholds=thresholds,
        child_groups=child_groups,
        policy_table=policy_table,
        empty_threshold=empty_threshold,
        empty_policy_idx=empty_policy_idx,
        welfare=policy_table["welfare_hat"].to_numpy(dtype=float),
        budget=policy_table["budget_hat"].to_numpy(dtype=float),
        budget_sd=policy_table["budget_sd"].to_numpy(dtype=float),
        budget_se=policy_table["budget_se"].to_numpy(dtype=float),
        penalized_value=policy_table["tradeoff_value_hat"].to_numpy(dtype=float),
        sample_rule_idx=sample_idx,
        modified_rule_idx=modified_idx,
        tradeoff_rule_idx=tradeoff_idx,
        modified_critical_value=critical_value,
    )


def selected_policy_table(grid: PolicyGrid) -> pd.DataFrame:
    rows = []
    for rule_name, idx in [
        ("sample_analog", grid.sample_rule_idx),
        ("modified_sample_analog", grid.modified_rule_idx),
        ("tradeoff", grid.tradeoff_rule_idx),
    ]:
        row = grid.policy_table.loc[idx].copy()
        row["rule"] = rule_name
        rows.append(row)
    columns = ["rule"] + [col for col in rows[0].index if col != "rule"]
    return pd.DataFrame(rows).loc[:, columns]


def policy_indicator(
    income: np.ndarray,
    child_group: np.ndarray,
    policy_row: pd.Series,
    child_groups: np.ndarray,
) -> np.ndarray:
    eligible = np.zeros(len(income), dtype=bool)
    for group in child_groups:
        suffix = "2plus" if group == child_groups[-1] and group >= 2 else str(group)
        threshold = float(policy_row[f"threshold_{suffix}"])
        eligible |= (child_group == group) & (income <= threshold)
    return eligible.astype(float)


def _select_best(
    policy_table: pd.DataFrame,
    *,
    feasibility_col: str,
    objective_col: str,
    empty_policy_idx: int,
) -> int:
    feasible = policy_table.loc[policy_table[feasibility_col].astype(bool)]
    if feasible.empty:
        return int(empty_policy_idx)
    max_objective = float(feasible[objective_col].max())
    tied = feasible.loc[np.isclose(feasible[objective_col], max_objective)]
    tied = tied.sort_values(
        by=["budget_hat", "is_empty_policy", "policy_id"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    return int(tied.iloc[0]["policy_id"])

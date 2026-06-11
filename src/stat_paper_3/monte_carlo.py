from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from stat_paper_3.config import Paper3Config
from stat_paper_3.data import Paper3Dataset
from stat_paper_3.policy import PolicyGrid


MONTE_CARLO_RULES = ("sample_analog", "modified_sample_analog", "tradeoff")
SUPPORTED_SAMPLING_MODES = {"bootstrap", "half_split_oos"}


@dataclass(slots=True)
class MonteCarloOutputs:
    draws: pd.DataFrame
    summary: pd.DataFrame


@dataclass(slots=True)
class PolicyMatrix:
    thresholds: np.ndarray
    child_groups: np.ndarray
    threshold_indices: np.ndarray
    threshold_table: pd.DataFrame
    matrix: np.ndarray
    empty_policy_idx: int


def run_paper3_monte_carlo(
    *,
    config: Paper3Config,
    dataset: Paper3Dataset,
    grid: PolicyGrid,
    budget: float,
) -> MonteCarloOutputs:
    mc = config.monte_carlo
    if mc.n_replications <= 0:
        raise ValueError("monte_carlo.n_replications must be positive.")
    sampling_mode = mc.sampling.lower()
    if sampling_mode not in SUPPORTED_SAMPLING_MODES:
        raise ValueError(f"Unsupported monte_carlo.sampling: {mc.sampling}")
    if mc.critical_value_source.lower() != "empirical_population":
        raise ValueError(
            "Only monte_carlo.critical_value_source='empirical_population' is currently supported."
        )

    income = dataset.data[config.data.income_col].to_numpy(dtype=float)
    policy_matrix = build_policy_matrix(
        income=income,
        child_group=dataset.child_group,
        threshold_min=config.policy.threshold_min,
        threshold_max=config.policy.threshold_max,
        threshold_step=config.policy.threshold_step,
    )
    _validate_policy_grid_alignment(policy_matrix=policy_matrix, grid=grid)

    benefit_hat = np.asarray(dataset.benefit_hat, dtype=float)
    cost_hat = np.asarray(dataset.cost_hat, dtype=float)
    n_obs = len(benefit_hat)
    if sampling_mode == "half_split_oos":
        sample_size = n_obs // 2 if mc.sample_size is None else int(mc.sample_size)
    else:
        sample_size = n_obs if mc.sample_size is None else int(mc.sample_size)
    if sample_size <= 0:
        raise ValueError("monte_carlo.sample_size must be positive when provided.")
    if sampling_mode == "half_split_oos" and sample_size >= n_obs:
        raise ValueError("half_split_oos requires monte_carlo.sample_size to be smaller than the dataset size.")
    critical_value = float(grid.modified_critical_value)

    population_values = policy_matrix.matrix @ np.column_stack([benefit_hat, cost_hat]) / n_obs
    population_welfare = population_values[:, 0]
    population_budget = population_values[:, 1]
    population_opt_idx = _select_best_index(
        feasible=population_budget <= budget,
        objective=population_welfare,
        budget_hat=population_budget,
        is_empty_policy=policy_matrix.threshold_table["is_empty_policy"].to_numpy(dtype=bool),
        policy_id=policy_matrix.threshold_table["policy_id"].to_numpy(dtype=int),
        empty_policy_idx=policy_matrix.empty_policy_idx,
    )
    population_opt_welfare = float(population_welfare[population_opt_idx])
    population_opt_budget = float(population_budget[population_opt_idx])

    rng = np.random.default_rng(mc.seed)
    draws: list[dict[str, object]] = []
    policy_id = policy_matrix.threshold_table["policy_id"].to_numpy(dtype=int)
    is_empty_policy = policy_matrix.threshold_table["is_empty_policy"].to_numpy(dtype=bool)
    cost_sq = cost_hat ** 2

    for replication in range(mc.n_replications):
        if sampling_mode == "half_split_oos":
            train_idx = rng.choice(n_obs, size=sample_size, replace=False)
            counts = np.zeros(n_obs, dtype=float)
            counts[train_idx] = 1.0
            eval_counts = 1.0 - counts
            evaluation_size = int(eval_counts.sum())
        else:
            indices = rng.integers(0, n_obs, size=sample_size)
            counts = np.bincount(indices, minlength=n_obs).astype(float)
            eval_counts = None
            evaluation_size = n_obs
        weighted = np.column_stack(
            [
                benefit_hat * counts,
                cost_hat * counts,
                cost_sq * counts,
            ]
        )
        sample_values = policy_matrix.matrix @ weighted / sample_size
        welfare_hat = sample_values[:, 0]
        budget_hat = sample_values[:, 1]
        budget_sq_hat = sample_values[:, 2]
        budget_var = np.maximum(budget_sq_hat - budget_hat ** 2, 1.0e-12)
        budget_se = np.sqrt(budget_var) / np.sqrt(sample_size)
        modified_budget_bound = budget_hat - critical_value * budget_se
        tradeoff_value_hat = welfare_hat - (
            config.rules.tradeoff_lambda / config.rules.welfare_conversion
        ) * np.maximum(budget_hat - budget, 0.0)
        if eval_counts is None:
            evaluation_welfare = population_welfare
            evaluation_budget = population_budget
            evaluation_opt_idx = population_opt_idx
        else:
            evaluation_values = policy_matrix.matrix @ np.column_stack(
                [benefit_hat * eval_counts, cost_hat * eval_counts]
            ) / evaluation_size
            evaluation_welfare = evaluation_values[:, 0]
            evaluation_budget = evaluation_values[:, 1]
            evaluation_opt_idx = _select_best_index(
                feasible=evaluation_budget <= budget,
                objective=evaluation_welfare,
                budget_hat=evaluation_budget,
                is_empty_policy=is_empty_policy,
                policy_id=policy_id,
                empty_policy_idx=policy_matrix.empty_policy_idx,
            )
        evaluation_opt_welfare = float(evaluation_welfare[evaluation_opt_idx])
        evaluation_opt_budget = float(evaluation_budget[evaluation_opt_idx])

        selected = {
            "sample_analog": _select_best_index(
                feasible=budget_hat <= budget,
                objective=welfare_hat,
                budget_hat=budget_hat,
                is_empty_policy=is_empty_policy,
                policy_id=policy_id,
                empty_policy_idx=policy_matrix.empty_policy_idx,
            ),
            "modified_sample_analog": _select_best_index(
                feasible=modified_budget_bound <= budget,
                objective=welfare_hat,
                budget_hat=budget_hat,
                is_empty_policy=is_empty_policy,
                policy_id=policy_id,
                empty_policy_idx=policy_matrix.empty_policy_idx,
            ),
            "tradeoff": int(np.argmax(tradeoff_value_hat)),
        }

        for rule, selected_idx in selected.items():
            pop_welfare = float(evaluation_welfare[selected_idx])
            pop_budget = float(evaluation_budget[selected_idx])
            budget_overrun = pop_budget - float(budget)
            welfare_gap = evaluation_opt_welfare - pop_welfare
            row: dict[str, object] = {
                "replication": replication,
                "rule": rule,
                "policy_id": int(policy_id[selected_idx]),
                "selection_size": int(sample_size),
                "evaluation_size": int(evaluation_size),
                "sample_welfare_hat": float(welfare_hat[selected_idx]),
                "sample_budget_hat": float(budget_hat[selected_idx]),
                "sample_budget_se": float(budget_se[selected_idx]),
                "sample_modified_budget_bound": float(modified_budget_bound[selected_idx]),
                "sample_tradeoff_value_hat": float(tradeoff_value_hat[selected_idx]),
                "evaluation_opt_policy_id": int(policy_id[evaluation_opt_idx]),
                "evaluation_opt_welfare": evaluation_opt_welfare,
                "evaluation_opt_budget": evaluation_opt_budget,
                "population_welfare": pop_welfare,
                "population_budget": pop_budget,
                "budget_overrun": budget_overrun,
                "infeasible": bool(pop_budget > float(budget) + mc.tolerance),
                "suboptimal": bool(pop_welfare < population_opt_welfare - mc.tolerance),
                "welfare_loss_signed": float(welfare_gap / max(abs(population_opt_welfare), 1.0e-12)),
                "welfare_loss_positive": float(max(welfare_gap, 0.0) / max(abs(population_opt_welfare), 1.0e-12)),
            }
            row.update(_threshold_columns_for_policy(policy_matrix.threshold_table.iloc[selected_idx]))
            draws.append(row)

    draw_df = pd.DataFrame(draws)
    draw_df = draw_df.loc[:, _draw_columns(draw_df)]
    summary_df = _summarize_draws(
        draw_df=draw_df,
        budget=float(budget),
        population_opt_policy_id=int(policy_id[population_opt_idx]),
        population_opt_welfare=population_opt_welfare,
        population_opt_budget=population_opt_budget,
        critical_value_source=mc.critical_value_source,
        critical_value=critical_value,
        sample_size=sample_size,
        sampling_mode=mc.sampling,
        seed=mc.seed,
    )
    return MonteCarloOutputs(draws=draw_df, summary=summary_df)


def build_policy_matrix(
    *,
    income: np.ndarray,
    child_group: np.ndarray,
    threshold_min: int,
    threshold_max: int,
    threshold_step: int,
) -> PolicyMatrix:
    empty_threshold = float(threshold_min - threshold_step)
    thresholds = np.concatenate(
        [
            np.array([empty_threshold], dtype=float),
            np.arange(threshold_min, threshold_max + threshold_step, threshold_step, dtype=float),
        ]
    )
    child_groups = np.sort(np.unique(child_group)).astype(int)
    threshold_indices = np.array(
        list(product(range(len(thresholds)), repeat=len(child_groups))),
        dtype=int,
    )
    rows: list[dict[str, object]] = []
    matrix = np.zeros((len(threshold_indices), len(income)), dtype=np.float64)
    for policy_idx, combo in enumerate(threshold_indices):
        eligible = np.zeros(len(income), dtype=bool)
        row: dict[str, object] = {
            "policy_id": policy_idx,
            "is_empty_policy": bool(np.all(thresholds[combo] == empty_threshold)),
        }
        for group, threshold_idx in zip(child_groups, combo, strict=True):
            threshold = float(thresholds[threshold_idx])
            suffix = "2plus" if group == child_groups[-1] and group >= 2 else str(group)
            row[f"threshold_{suffix}"] = threshold
            eligible |= (child_group == group) & (income <= threshold)
        rows.append(row)
        matrix[policy_idx, :] = eligible.astype(float)
    threshold_table = pd.DataFrame(rows)
    empty_policy_idx = int(threshold_table.loc[threshold_table["is_empty_policy"]].iloc[0]["policy_id"])
    return PolicyMatrix(
        thresholds=thresholds,
        child_groups=child_groups,
        threshold_indices=threshold_indices,
        threshold_table=threshold_table,
        matrix=matrix,
        empty_policy_idx=empty_policy_idx,
    )


def _validate_policy_grid_alignment(*, policy_matrix: PolicyMatrix, grid: PolicyGrid) -> None:
    if len(policy_matrix.threshold_table) != len(grid.policy_table):
        raise RuntimeError("Monte Carlo policy matrix does not match the main policy grid size.")
    threshold_cols = [col for col in grid.policy_table.columns if col.startswith("threshold_")]
    for col in threshold_cols:
        if col not in policy_matrix.threshold_table.columns:
            raise RuntimeError(f"Monte Carlo policy matrix is missing {col}.")
        if not np.allclose(
            policy_matrix.threshold_table[col].to_numpy(dtype=float),
            grid.policy_table[col].to_numpy(dtype=float),
        ):
            raise RuntimeError(f"Monte Carlo policy matrix does not align with {col}.")


def _select_best_index(
    *,
    feasible: np.ndarray,
    objective: np.ndarray,
    budget_hat: np.ndarray,
    is_empty_policy: np.ndarray,
    policy_id: np.ndarray,
    empty_policy_idx: int,
) -> int:
    feasible = np.asarray(feasible, dtype=bool)
    if not np.any(feasible):
        return int(empty_policy_idx)
    max_objective = float(np.max(objective[feasible]))
    tied = np.flatnonzero(feasible & np.isclose(objective, max_objective))
    order = np.lexsort((policy_id[tied], is_empty_policy[tied].astype(int), budget_hat[tied]))
    return int(tied[order[0]])


def _threshold_columns_for_policy(row: pd.Series) -> dict[str, float]:
    return {
        "threshold_0": float(row["threshold_0"]) if "threshold_0" in row else np.nan,
        "threshold_1": float(row["threshold_1"]) if "threshold_1" in row else np.nan,
        "threshold_2plus": float(row["threshold_2plus"]) if "threshold_2plus" in row else np.nan,
    }


def _draw_columns(draw_df: pd.DataFrame) -> list[str]:
    columns = [
        "replication",
        "rule",
        "policy_id",
        "threshold_0",
        "threshold_1",
        "threshold_2plus",
        "selection_size",
        "evaluation_size",
        "sample_welfare_hat",
        "sample_budget_hat",
        "sample_budget_se",
        "sample_modified_budget_bound",
        "sample_tradeoff_value_hat",
        "evaluation_opt_policy_id",
        "evaluation_opt_welfare",
        "evaluation_opt_budget",
        "population_welfare",
        "population_budget",
        "budget_overrun",
        "infeasible",
        "suboptimal",
        "welfare_loss_signed",
        "welfare_loss_positive",
    ]
    return [col for col in columns if col in draw_df.columns]


def _summarize_draws(
    *,
    draw_df: pd.DataFrame,
    budget: float,
    population_opt_policy_id: int,
    population_opt_welfare: float,
    population_opt_budget: float,
    critical_value_source: str,
    critical_value: float,
    sample_size: int,
    sampling_mode: str,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for rule in MONTE_CARLO_RULES:
        group = draw_df.loc[draw_df["rule"] == rule].copy()
        modal_thresholds, modal_share = _modal_thresholds(group)
        avg_evaluation_opt_welfare = (
            float(group["evaluation_opt_welfare"].mean())
            if "evaluation_opt_welfare" in group
            else population_opt_welfare
        )
        avg_evaluation_opt_budget = (
            float(group["evaluation_opt_budget"].mean())
            if "evaluation_opt_budget" in group
            else population_opt_budget
        )
        rows.append(
            {
                "rule": rule,
                "n_replications": int(len(group)),
                "infeasible_rate": float(group["infeasible"].mean()),
                "suboptimal_rate": float(group["suboptimal"].mean()),
                "avg_population_welfare": float(group["population_welfare"].mean()),
                "avg_population_budget": float(group["population_budget"].mean()),
                "avg_budget_overrun": float(group["budget_overrun"].mean()),
                "avg_welfare_loss_signed": float(group["welfare_loss_signed"].mean()),
                "avg_welfare_loss_positive": float(group["welfare_loss_positive"].mean()),
                "sd_population_welfare": float(group["population_welfare"].std(ddof=1))
                if len(group) > 1
                else 0.0,
                "sd_population_budget": float(group["population_budget"].std(ddof=1))
                if len(group) > 1
                else 0.0,
                "modal_threshold_0": modal_thresholds["threshold_0"],
                "modal_threshold_1": modal_thresholds["threshold_1"],
                "modal_threshold_2plus": modal_thresholds["threshold_2plus"],
                "modal_threshold_share": modal_share,
                "budget": budget,
                "population_opt_policy_id": population_opt_policy_id,
                "population_opt_welfare": population_opt_welfare,
                "population_opt_budget": population_opt_budget,
                "avg_evaluation_opt_welfare": avg_evaluation_opt_welfare,
                "avg_evaluation_opt_budget": avg_evaluation_opt_budget,
                "critical_value_source": critical_value_source,
                "critical_value": critical_value,
                "sample_size": sample_size,
                "selection_size": int(group["selection_size"].iloc[0]) if "selection_size" in group else sample_size,
                "evaluation_size": int(group["evaluation_size"].iloc[0]) if "evaluation_size" in group else sample_size,
                "sampling_mode": sampling_mode,
                "seed": seed,
            }
        )
    return pd.DataFrame(rows)


def _modal_thresholds(group: pd.DataFrame) -> tuple[dict[str, float], float]:
    threshold_cols = ["threshold_0", "threshold_1", "threshold_2plus"]
    counts = (
        group.groupby(threshold_cols, dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", *threshold_cols], ascending=[False, True, True, True], kind="mergesort")
    )
    row = counts.iloc[0]
    return (
        {col: float(row[col]) if pd.notna(row[col]) else np.nan for col in threshold_cols},
        float(row["count"] / len(group)),
    )

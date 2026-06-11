from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stat_paper.run_utils import build_base_metadata, clear_outputs, write_effective_config_and_metadata, write_run_status
from stat_paper_3.config import load_config
from stat_paper_3.data import Paper3Dataset, build_paper3_dataset_from_frame, load_paper3_dataset
from stat_paper_3.monte_carlo import run_paper3_monte_carlo
from stat_paper_3.policy import PolicyGrid, build_policy_grid, policy_indicator, selected_policy_table


PAPER3_OUTPUT_FILES = {
    "policy_catalog.csv",
    "selected_policies.csv",
    "paper3_main_table.csv",
    "paper3_policy_plot.csv",
    "paper3_group_summary.csv",
    "paper3_diagnostics.csv",
    "paper3_cost_comparison.csv",
    "paper3_bootstrap.csv",
    "paper3_monte_carlo_draws.csv",
    "paper3_monte_carlo_summary.csv",
    "effective_config.yaml",
    "metadata.json",
    "run_status.json",
}


def run_from_config(path: str | Path) -> Path:
    config, raw_config = load_config(path)
    output_dir = config.output_dir / config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_known_outputs(output_dir)
    _write_run_status(output_dir=output_dir, status="running", config_path=path, run_name=config.run_name)

    try:
        dataset = load_paper3_dataset(config.data, children_cap=config.policy.children_cap)
        effective_budget = _resolve_effective_budget(config=config, dataset=dataset)
        grid = _fit_rules(config=config, dataset=dataset, budget=effective_budget)

        policy_catalog = grid.policy_table.copy()
        policy_catalog.to_csv(output_dir / "policy_catalog.csv", index=False)

        selected = selected_policy_table(grid)
        selected.to_csv(output_dir / "selected_policies.csv", index=False)

        _build_main_table(config=config, dataset=dataset, grid=grid, effective_budget=effective_budget).to_csv(
            output_dir / "paper3_main_table.csv", index=False
        )
        _build_policy_plot_df(config=config, dataset=dataset, selected=selected, grid=grid).to_csv(
            output_dir / "paper3_policy_plot.csv", index=False
        )
        _build_group_summary(config=config, dataset=dataset).to_csv(
            output_dir / "paper3_group_summary.csv", index=False
        )
        _build_diagnostics(config=config, dataset=dataset, grid=grid, effective_budget=effective_budget).to_csv(
            output_dir / "paper3_diagnostics.csv", index=False
        )
        _build_cost_comparison(config=config, dataset=dataset, grid=grid).to_csv(
            output_dir / "paper3_cost_comparison.csv", index=False
        )

        if config.bootstrap.enabled:
            _bootstrap_rules(
                config=config,
                dataset=dataset,
                selected=selected,
                grid=grid,
                effective_budget=effective_budget,
            ).to_csv(output_dir / "paper3_bootstrap.csv", index=False)

        if config.monte_carlo.enabled:
            monte_carlo = run_paper3_monte_carlo(
                config=config,
                dataset=dataset,
                grid=grid,
                budget=effective_budget,
            )
            monte_carlo.draws.to_csv(output_dir / "paper3_monte_carlo_draws.csv", index=False)
            monte_carlo.summary.to_csv(output_dir / "paper3_monte_carlo_summary.csv", index=False)

        _save_metadata(
            output_dir=output_dir,
            raw_config=raw_config,
            config_path=path,
            config=config,
            dataset=dataset,
            grid=grid,
            effective_budget=effective_budget,
        )
        _write_run_status(
            output_dir=output_dir,
            status="complete",
            config_path=path,
            run_name=config.run_name,
            effective_budget=effective_budget,
        )
    except Exception as exc:
        _write_run_status(
            output_dir=output_dir,
            status="failed",
            config_path=path,
            run_name=config.run_name,
            error=str(exc),
        )
        raise
    return output_dir


def _clear_known_outputs(output_dir: Path) -> None:
    clear_outputs(output_dir, sorted(PAPER3_OUTPUT_FILES))


def _write_run_status(
    *,
    output_dir: Path,
    status: str,
    config_path: str | Path,
    run_name: str,
    effective_budget: float | None = None,
    error: str | None = None,
) -> None:
    extra: dict[str, object] = {}
    if effective_budget is not None:
        extra["effective_budget"] = float(effective_budget)
    write_run_status(
        output_dir=output_dir,
        status=status,
        config_path=config_path,
        run_name=run_name,
        extra=extra,
        error=error,
    )


def _fit_rules(config, dataset: Paper3Dataset, *, budget: float) -> PolicyGrid:
    return build_policy_grid(
        income=dataset.data[config.data.income_col].to_numpy(dtype=float),
        child_group=dataset.child_group,
        benefit_hat=dataset.benefit_hat,
        cost_hat=dataset.cost_hat,
        budget=budget,
        modified_alpha=config.rules.modified_alpha,
        gaussian_draws=config.rules.gaussian_draws,
        tradeoff_lambda=config.rules.tradeoff_lambda,
        welfare_conversion=config.rules.welfare_conversion,
        threshold_min=config.policy.threshold_min,
        threshold_max=config.policy.threshold_max,
        threshold_step=config.policy.threshold_step,
        seed=config.seed,
    )


def _resolve_effective_budget(config, dataset: Paper3Dataset) -> float:
    source = config.rules.budget_source.lower()
    if source == "fixed":
        return float(config.rules.budget)
    if source == "status_quo_main":
        status_quo = _status_quo_main_stats(config=config, dataset=dataset)
        return float(status_quo["budget_hat"])
    raise ValueError(f"Unsupported Paper 3 budget_source: {config.rules.budget_source}")


def _status_quo_main_stats(config, dataset: Paper3Dataset) -> dict[str, float]:
    return _policy_stats_for_threshold(
        income=dataset.data[config.data.income_col].to_numpy(dtype=float),
        child_group=dataset.child_group,
        benefit_hat=dataset.benefit_hat,
        cost_hat=dataset.cost_hat,
        threshold=config.policy.status_quo_threshold,
        child_groups=np.sort(np.unique(dataset.child_group)).astype(int),
        empty_threshold=float(config.policy.threshold_min - config.policy.threshold_step),
    )


def _build_main_table(
    config,
    dataset: Paper3Dataset,
    grid: PolicyGrid,
    *,
    effective_budget: float,
) -> pd.DataFrame:
    rows = []
    selected = selected_policy_table(grid)
    threshold_cols = [col for col in selected.columns if col.startswith("threshold_")]
    for _, row in selected.iterrows():
        out = {
            "rule": row["rule"],
            "budget_source": config.rules.budget_source,
            "budget_target": float(effective_budget),
            "welfare_hat": float(row["welfare_hat"]),
            "budget_hat": float(row["budget_hat"]),
            "budget_overrun": float(row["budget_hat"] - effective_budget),
            "budget_se": float(row["budget_se"]),
            "modified_budget_bound": float(row["modified_budget_bound"]),
            "critical_value": float(grid.modified_critical_value),
            "is_empty_policy": bool(row["is_empty_policy"]),
        }
        for col in threshold_cols:
            out[col] = float(row[col])
        rows.append(out)

    status_quo = _status_quo_main_stats(config=config, dataset=dataset)
    status_row = {
        "rule": "status_quo_138",
        "budget_source": config.rules.budget_source,
        "budget_target": float(effective_budget),
        "welfare_hat": status_quo["welfare_hat"],
        "budget_hat": status_quo["budget_hat"],
        "budget_overrun": status_quo["budget_hat"] - effective_budget,
        "budget_se": status_quo["budget_se"],
        "modified_budget_bound": np.nan,
        "critical_value": float(grid.modified_critical_value),
        "is_empty_policy": False,
    }
    for group in grid.child_groups:
        suffix = "2plus" if group == grid.child_groups[-1] and group >= 2 else str(group)
        status_row[f"threshold_{suffix}"] = float(config.policy.status_quo_threshold)
    rows.append(status_row)
    return pd.DataFrame(rows)


def _build_policy_plot_df(config, dataset: Paper3Dataset, selected: pd.DataFrame, grid: PolicyGrid) -> pd.DataFrame:
    rows = []
    income = dataset.data[config.data.income_col].to_numpy(dtype=float)
    for group in grid.child_groups:
        suffix = "2plus" if group == grid.child_groups[-1] and group >= 2 else str(group)
        mask = dataset.child_group == group
        group_income = income[mask]
        base = {
            "children_group": int(group),
            "group_label": suffix,
            "sample_size": int(mask.sum()),
            "income_mean": float(group_income.mean()) if mask.any() else np.nan,
            "income_p25": float(np.quantile(group_income, 0.25)) if mask.any() else np.nan,
            "income_p50": float(np.quantile(group_income, 0.50)) if mask.any() else np.nan,
            "income_p75": float(np.quantile(group_income, 0.75)) if mask.any() else np.nan,
            "status_quo_threshold": float(config.policy.status_quo_threshold),
        }
        for _, row in selected.iterrows():
            item = dict(base)
            item["rule"] = row["rule"]
            item["threshold"] = float(row[f"threshold_{suffix}"])
            item["is_empty_policy"] = bool(row["is_empty_policy"])
            rows.append(item)
    return pd.DataFrame(rows)


def _build_group_summary(config, dataset: Paper3Dataset) -> pd.DataFrame:
    df = dataset.data.copy()
    df["benefit_hat"] = dataset.benefit_hat
    df["cost_hat"] = dataset.cost_hat
    df["cost_main_observed"] = dataset.cost_main_observed
    if dataset.cost_alt_observed is not None:
        df["cost_alt_observed"] = dataset.cost_alt_observed
    agg_map = {
        "sample_size": (config.data.outcome_col, "size"),
        "benefit_hat_mean": ("benefit_hat", "mean"),
        "cost_hat_mean": ("cost_hat", "mean"),
        "cost_main_observed_mean": ("cost_main_observed", "mean"),
        "income_mean": (config.data.income_col, "mean"),
    }
    if dataset.cost_alt_observed is not None:
        agg_map["cost_alt_observed_mean"] = ("cost_alt_observed", "mean")
    return df.groupby("children_group", sort=True).agg(**agg_map).reset_index()


def _build_diagnostics(
    config,
    dataset: Paper3Dataset,
    grid: PolicyGrid,
    *,
    effective_budget: float,
) -> pd.DataFrame:
    status_quo_main = _status_quo_main_stats(config=config, dataset=dataset)
    eligible_status_quo = _uniform_threshold_indicator(
        income=dataset.data[config.data.income_col].to_numpy(dtype=float),
        threshold=config.policy.status_quo_threshold,
    )
    raw_3300_status_quo = float(
        np.mean(
            dataset.data[config.data.enrollment_col].to_numpy(dtype=float)
            * float(config.data.cost_per_enrollee)
            * eligible_status_quo.astype(float)
        )
    )
    diagnostics = [
        {"metric": "n_obs", "value": float(len(dataset.data))},
        {"metric": "household_count", "value": float(dataset.data[config.data.household_col].nunique())},
        {"metric": "children_groups_cap", "value": float(config.policy.children_cap)},
        {"metric": "treatment_rate", "value": float(dataset.data[config.data.treatment_col].mean())},
        {"metric": "outcome_mean", "value": float(dataset.data[config.data.outcome_col].mean())},
        {"metric": "enrollment_mean", "value": float(dataset.data[config.data.enrollment_col].mean())},
        {"metric": "propensity_mean", "value": float(dataset.propensity.mean())},
        {"metric": "propensity_min", "value": float(dataset.propensity.min())},
        {"metric": "propensity_max", "value": float(dataset.propensity.max())},
        {"metric": "propensity_mode", "value": config.data.propensity.mode},
        {"metric": "propensity_feature_count", "value": float(len(config.data.propensity.feature_cols))},
        {"metric": "benefit_hat_mean", "value": float(dataset.benefit_hat.mean())},
        {"metric": "cost_hat_mean", "value": float(dataset.cost_hat.mean())},
        {"metric": "cost_main_observed_mean", "value": float(dataset.cost_main_observed.mean())},
        {
            "metric": "status_quo_enrollment_rate",
            "value": float(dataset.data.loc[eligible_status_quo, config.data.enrollment_col].mean()),
        },
        {
            "metric": "status_quo_budget_calibration_3300",
            "value": raw_3300_status_quo,
        },
        {"metric": "raw_3300_status_quo", "value": raw_3300_status_quo},
        {"metric": "status_quo_budget_hat_main", "value": float(status_quo_main["budget_hat"])},
        {"metric": "aipw_status_quo_main", "value": float(status_quo_main["budget_hat"])},
        {"metric": "status_quo_welfare_hat", "value": float(status_quo_main["welfare_hat"])},
        {"metric": "budget_source", "value": config.rules.budget_source},
        {"metric": "configured_budget", "value": float(config.rules.budget)},
        {"metric": "budget_target", "value": float(effective_budget)},
        {"metric": "effective_budget", "value": float(effective_budget)},
        {"metric": "modified_critical_value", "value": float(grid.modified_critical_value)},
        {"metric": "bootstrap_mode", "value": config.bootstrap.mode},
    ]
    if dataset.cost_alt_observed is not None:
        diagnostics.append(
            {
                "metric": "status_quo_budget_observed_alt",
                "value": float(np.mean(dataset.cost_alt_observed * eligible_status_quo.astype(float))),
            }
        )
    return pd.DataFrame(diagnostics)


def _build_cost_comparison(config, dataset: Paper3Dataset, grid: PolicyGrid) -> pd.DataFrame:
    income = dataset.data[config.data.income_col].to_numpy(dtype=float)
    eligible_status_quo = _uniform_threshold_indicator(income=income, threshold=config.policy.status_quo_threshold)
    rows = [
        {
            "scope": "full_sample",
            "cost_definition": f"main_{config.data.cost_col_main}",
            "mean_cost": float(np.mean(dataset.cost_main_observed)),
        },
        {
            "scope": "status_quo_138",
            "cost_definition": f"main_{config.data.cost_col_main}",
            "mean_cost": float(np.mean(dataset.cost_main_observed * eligible_status_quo.astype(float))),
        },
        {
            "scope": "status_quo_138",
            "cost_definition": "budget_calibration_3300",
            "mean_cost": float(
                np.mean(
                    dataset.data[config.data.enrollment_col].to_numpy(dtype=float)
                    * float(config.data.cost_per_enrollee)
                    * eligible_status_quo.astype(float)
                )
            ),
        },
    ]
    if dataset.cost_alt_observed is not None:
        rows.extend(
            [
                {
                    "scope": "full_sample",
                    "cost_definition": f"alt_{config.data.alt_cost_col}",
                    "mean_cost": float(np.mean(dataset.cost_alt_observed)),
                },
                {
                    "scope": "status_quo_138",
                    "cost_definition": f"alt_{config.data.alt_cost_col}",
                    "mean_cost": float(np.mean(dataset.cost_alt_observed * eligible_status_quo.astype(float))),
                },
            ]
        )
    return pd.DataFrame(rows)


def _policy_stats_for_threshold(
    *,
    income: np.ndarray,
    child_group: np.ndarray,
    benefit_hat: np.ndarray,
    cost_hat: np.ndarray,
    threshold: float,
    child_groups: np.ndarray,
    empty_threshold: float,
) -> dict[str, float]:
    eligible = np.zeros(len(income), dtype=float)
    applied_threshold = max(float(threshold), float(empty_threshold))
    for group in child_groups:
        eligible += ((child_group == group) & (income <= applied_threshold)).astype(float)
    benefit_score = benefit_hat * eligible
    cost_score = cost_hat * eligible
    budget_hat = float(cost_score.mean())
    budget_sd = float(np.sqrt(max(np.mean(cost_score ** 2) - budget_hat ** 2, 1e-12)))
    return {
        "welfare_hat": float(benefit_score.mean()),
        "budget_hat": budget_hat,
        "budget_se": budget_sd / np.sqrt(len(income)),
    }


def _bootstrap_rules(
    config,
    dataset: Paper3Dataset,
    selected: pd.DataFrame,
    grid: PolicyGrid,
    *,
    effective_budget: float,
) -> pd.DataFrame:
    if config.bootstrap.mode == "fixed_policy":
        return _bootstrap_fixed_policy(
            config=config,
            dataset=dataset,
            selected=selected,
            grid=grid,
            effective_budget=effective_budget,
        )
    if config.bootstrap.mode != "refit_rules":
        raise ValueError(f"Unsupported bootstrap mode: {config.bootstrap.mode}")

    household_ids = dataset.data[config.data.household_col].to_numpy()
    unique_households = np.unique(household_ids)
    household_index = {hh: np.flatnonzero(household_ids == hh) for hh in unique_households}
    rng = np.random.default_rng(config.bootstrap.seed)
    rows = []

    for bootstrap_id in range(config.bootstrap.n_bootstrap):
        sampled_households = rng.choice(unique_households, size=len(unique_households), replace=True)
        indices = np.concatenate([household_index[hh] for hh in sampled_households])
        boot_df = dataset.data.iloc[indices].reset_index(drop=True)
        boot_dataset = build_paper3_dataset_from_frame(
            df=boot_df,
            config=config.data,
            children_cap=config.policy.children_cap,
        )
        boot_grid = _fit_rules(config=config, dataset=boot_dataset, budget=effective_budget)
        boot_selected = selected_policy_table(boot_grid)
        for _, row in boot_selected.iterrows():
            rows.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "rule": row["rule"],
                    "budget_target": float(effective_budget),
                    "welfare_hat": float(row["welfare_hat"]),
                    "budget_hat": float(row["budget_hat"]),
                    "budget_overrun": float(row["budget_hat"] - effective_budget),
                    "is_empty_policy": bool(row["is_empty_policy"]),
                }
            )

    return _summarize_bootstrap(pd.DataFrame(rows), alpha=config.bootstrap.alpha)


def _bootstrap_fixed_policy(
    config,
    dataset: Paper3Dataset,
    selected: pd.DataFrame,
    grid: PolicyGrid,
    *,
    effective_budget: float,
) -> pd.DataFrame:
    household_ids = dataset.data[config.data.household_col].to_numpy()
    income = dataset.data[config.data.income_col].to_numpy(dtype=float)
    unique_households = np.unique(household_ids)
    household_index = {hh: np.flatnonzero(household_ids == hh) for hh in unique_households}
    rng = np.random.default_rng(config.bootstrap.seed)
    rows = []

    for bootstrap_id in range(config.bootstrap.n_bootstrap):
        sampled_households = rng.choice(unique_households, size=len(unique_households), replace=True)
        indices = np.concatenate([household_index[hh] for hh in sampled_households])
        for _, row in selected.iterrows():
            eligible = policy_indicator(
                income=income[indices],
                child_group=dataset.child_group[indices],
                policy_row=row,
                child_groups=grid.child_groups,
            )
            welfare_hat = float(np.mean(dataset.benefit_hat[indices] * eligible))
            budget_hat = float(np.mean(dataset.cost_hat[indices] * eligible))
            rows.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "rule": row["rule"],
                    "budget_target": float(effective_budget),
                    "welfare_hat": welfare_hat,
                    "budget_hat": budget_hat,
                    "budget_overrun": budget_hat - effective_budget,
                    "is_empty_policy": bool(row["is_empty_policy"]),
                }
            )

    return _summarize_bootstrap(pd.DataFrame(rows), alpha=config.bootstrap.alpha)


def _summarize_bootstrap(bootstrap_df: pd.DataFrame, *, alpha: float) -> pd.DataFrame:
    return (
        bootstrap_df.groupby("rule", sort=True)
        .agg(
            budget_target=("budget_target", "first"),
            welfare_mean=("welfare_hat", "mean"),
            welfare_ci_lower=("welfare_hat", lambda s: float(np.quantile(s, alpha / 2))),
            welfare_ci_upper=("welfare_hat", lambda s: float(np.quantile(s, 1 - alpha / 2))),
            budget_mean=("budget_hat", "mean"),
            budget_ci_lower=("budget_hat", lambda s: float(np.quantile(s, alpha / 2))),
            budget_ci_upper=("budget_hat", lambda s: float(np.quantile(s, 1 - alpha / 2))),
            budget_overrun_mean=("budget_overrun", "mean"),
            empty_policy_rate=("is_empty_policy", "mean"),
        )
        .reset_index()
    )


def _uniform_threshold_indicator(*, income: np.ndarray, threshold: float) -> np.ndarray:
    return (income <= threshold)


def _save_metadata(
    output_dir: Path,
    raw_config: dict,
    config_path: str | Path,
    config,
    dataset: Paper3Dataset,
    grid: PolicyGrid,
    *,
    effective_budget: float,
) -> None:
    metadata = build_base_metadata(
        config_path=config_path,
        package_names=["numpy", "pandas", "PyYAML"],
    )
    metadata.update(
        {
            "sample_size": len(dataset.data),
            "child_groups": grid.child_groups.tolist(),
            "threshold_grid": grid.thresholds.tolist(),
            "empty_threshold": grid.empty_threshold,
            "modified_critical_value": grid.modified_critical_value,
            "budget_source": config.rules.budget_source,
            "configured_budget": config.rules.budget,
            "budget_target": effective_budget,
            "effective_budget": effective_budget,
            "cost_definition_main": config.data.cost_col_main,
            "cost_definition_alt": config.data.alt_cost_col,
            "bootstrap_mode": config.bootstrap.mode,
            "monte_carlo_enabled": config.monte_carlo.enabled,
            "monte_carlo_n_replications": config.monte_carlo.n_replications,
            "monte_carlo_sample_size": (
                len(dataset.data) if config.monte_carlo.sample_size is None else config.monte_carlo.sample_size
            ),
            "monte_carlo_sampling": config.monte_carlo.sampling,
            "monte_carlo_seed": config.monte_carlo.seed,
            "monte_carlo_critical_value_source": config.monte_carlo.critical_value_source,
        }
    )
    write_effective_config_and_metadata(output_dir=output_dir, raw_config=raw_config, metadata=metadata)

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class Paper3PropensityConfig:
    mode: str
    feature_cols: list[str]


@dataclass(slots=True)
class Paper3DataConfig:
    path: Path
    sample_filter_col: str
    sample_mode: str
    treatment_col: str
    outcome_col: str
    enrollment_col: str
    income_col: str
    children_col: str
    household_col: str
    strict_children_source_col: str | None
    propensity: Paper3PropensityConfig
    cost_col_main: str
    cost_per_enrollee: float
    alt_cost_col: str | None


@dataclass(slots=True)
class Paper3PolicyConfig:
    children_cap: int
    threshold_min: int
    threshold_max: int
    threshold_step: int
    status_quo_threshold: float


@dataclass(slots=True)
class Paper3RuleConfig:
    budget: float
    budget_source: str
    modified_alpha: float
    gaussian_draws: int
    tradeoff_lambda: float
    welfare_conversion: float


@dataclass(slots=True)
class Paper3BootstrapConfig:
    enabled: bool
    mode: str
    n_bootstrap: int
    alpha: float
    seed: int


@dataclass(slots=True)
class Paper3MonteCarloConfig:
    enabled: bool
    n_replications: int
    sample_size: int | None
    sampling: str
    seed: int
    critical_value_source: str
    tolerance: float


@dataclass(slots=True)
class Paper3Config:
    run_name: str
    output_dir: Path
    seed: int
    data: Paper3DataConfig
    policy: Paper3PolicyConfig
    rules: Paper3RuleConfig
    bootstrap: Paper3BootstrapConfig
    monte_carlo: Paper3MonteCarloConfig


def load_config(path: str | Path) -> tuple[Paper3Config, dict[str, Any]]:
    raw_path = Path(path)
    with raw_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    config = Paper3Config(
        run_name=str(raw["run_name"]),
        output_dir=Path(raw["output_dir"]),
        seed=int(raw.get("seed", 42)),
        data=Paper3DataConfig(
            path=Path(raw["data"]["path"]),
            sample_filter_col=str(raw["data"]["sample_filter_col"]),
            sample_mode=str(raw["data"].get("sample_mode", "base")),
            treatment_col=str(raw["data"]["treatment_col"]),
            outcome_col=str(raw["data"]["outcome_col"]),
            enrollment_col=str(raw["data"]["enrollment_col"]),
            income_col=str(raw["data"]["income_col"]),
            children_col=str(raw["data"]["children_col"]),
            household_col=str(raw["data"]["household_col"]),
            strict_children_source_col=raw["data"].get("strict_children_source_col", "num19_0m"),
            propensity=Paper3PropensityConfig(
                mode=str(raw["data"].get("propensity", {}).get("mode", "estimated")),
                feature_cols=list(raw["data"].get("propensity", {}).get("feature_cols", [])),
            ),
            cost_col_main=str(raw["data"].get("cost_col_main", "C_annual_spend")),
            cost_per_enrollee=float(raw["data"].get("cost_per_enrollee", 3300.0)),
            alt_cost_col=raw["data"].get("alt_cost_col", "C_annual_count"),
        ),
        policy=Paper3PolicyConfig(
            children_cap=int(raw["policy"].get("children_cap", 2)),
            threshold_min=int(raw["policy"].get("threshold_min", 0)),
            threshold_max=int(raw["policy"].get("threshold_max", 500)),
            threshold_step=int(raw["policy"].get("threshold_step", 50)),
            status_quo_threshold=float(raw["policy"].get("status_quo_threshold", 138.0)),
        ),
        rules=Paper3RuleConfig(
            budget=float(raw["rules"].get("budget", 1377.0)),
            budget_source=str(raw["rules"].get("budget_source", "fixed")),
            modified_alpha=float(raw["rules"].get("modified_alpha", 0.05)),
            gaussian_draws=int(raw["rules"].get("gaussian_draws", 10000)),
            tradeoff_lambda=float(raw["rules"].get("tradeoff_lambda", 1.0)),
            welfare_conversion=float(raw["rules"].get("welfare_conversion", 60000.0)),
        ),
        bootstrap=Paper3BootstrapConfig(
            enabled=bool(raw.get("bootstrap", {}).get("enabled", True)),
            mode=str(raw.get("bootstrap", {}).get("mode", "refit_rules")),
            n_bootstrap=int(raw.get("bootstrap", {}).get("n_bootstrap", 200)),
            alpha=float(raw.get("bootstrap", {}).get("alpha", 0.05)),
            seed=int(raw.get("bootstrap", {}).get("seed", raw.get("seed", 42))),
        ),
        monte_carlo=Paper3MonteCarloConfig(
            enabled=bool(raw.get("monte_carlo", {}).get("enabled", False)),
            n_replications=int(raw.get("monte_carlo", {}).get("n_replications", 500)),
            sample_size=(
                None
                if raw.get("monte_carlo", {}).get("sample_size", None) is None
                else int(raw.get("monte_carlo", {}).get("sample_size"))
            ),
            sampling=str(raw.get("monte_carlo", {}).get("sampling", "bootstrap")),
            seed=int(raw.get("monte_carlo", {}).get("seed", raw.get("seed", 42))),
            critical_value_source=str(
                raw.get("monte_carlo", {}).get("critical_value_source", "empirical_population")
            ),
            tolerance=float(raw.get("monte_carlo", {}).get("tolerance", 1.0e-9)),
        ),
    )
    return config, raw

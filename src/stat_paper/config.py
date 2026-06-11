from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class PropensityConfig:
    mode: str
    feature_cols: list[str]


@dataclass(slots=True)
class DataConfig:
    dataset_type: str
    path: Path
    split_col: str
    train_value: str
    test_value: str
    feature_cols: list[str]
    all_feature_cols: list[str]
    treatment_col: str
    outcome_col: str
    cost_col: str
    sample_filter_col: str | None
    propensity: PropensityConfig


@dataclass(slots=True)
class MethodConfig:
    name: str
    params: dict[str, Any]


@dataclass(slots=True)
class EvaluationConfig:
    budget_strategy: dict[str, Any] | None
    mode: str
    budgets: list[float] | None
    nuisance: dict[str, Any] | None = None
    bootstrap: dict[str, Any] | None = None


@dataclass(slots=True)
class RunConfig:
    run_name: str
    seed: int
    data: DataConfig
    output_dir: Path
    methods: list[MethodConfig]
    evaluation: EvaluationConfig


def load_config(path: str | Path) -> tuple[RunConfig, dict[str, Any]]:
    raw_path = Path(path)
    with raw_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    method_feature_cols: list[str] = []
    for item in raw["methods"]:
        method_feature_cols.extend(list(item.get("feature_cols", [])))
    all_feature_cols = list(dict.fromkeys(list(raw["data"]["feature_cols"]) + method_feature_cols))

    data_cfg = DataConfig(
        dataset_type=raw["data"].get("dataset_type", "criteo"),
        path=Path(raw["data"]["path"]),
        split_col=raw["data"]["split_col"],
        train_value=raw["data"]["train_value"],
        test_value=raw["data"]["test_value"],
        feature_cols=list(raw["data"]["feature_cols"]),
        all_feature_cols=all_feature_cols,
        treatment_col=raw["data"]["treatment_col"],
        outcome_col=raw["data"]["outcome_col"],
        cost_col=raw["data"]["cost_col"],
        sample_filter_col=raw["data"].get("sample_filter_col"),
        propensity=PropensityConfig(
            mode=raw["data"].get("propensity", {}).get("mode", "constant"),
            feature_cols=list(raw["data"].get("propensity", {}).get("feature_cols", [])),
        ),
    )
    methods = [
        MethodConfig(name=item["name"], params={k: v for k, v in item.items() if k != "name"})
        for item in raw["methods"]
    ]
    evaluation_cfg = EvaluationConfig(
        budget_strategy=raw["evaluation"].get("budget_strategy"),
        mode=raw["evaluation"].get("mode", "ipw"),
        budgets=list(raw["evaluation"].get("budgets", [])) or None,
        nuisance=raw["evaluation"].get("nuisance"),
        bootstrap=raw["evaluation"].get("bootstrap"),
    )
    config = RunConfig(
        run_name=raw["run_name"],
        seed=int(raw["seed"]),
        data=data_cfg,
        output_dir=Path(raw["output_dir"]),
        methods=methods,
        evaluation=evaluation_cfg,
    )
    return config, raw

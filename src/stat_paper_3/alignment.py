from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stat_paper.run_utils import (
    build_base_metadata,
    clear_outputs,
    write_effective_config_and_metadata,
    write_run_status,
)
from stat_paper_3.config import load_config
from stat_paper_3.data import apply_sample_mode, build_paper3_dataset_from_frame


def run_alignment(path: str | Path) -> Path:
    config, raw_config = load_config(path)
    output_dir = config.output_dir / config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    clear_outputs(
        output_dir,
        [
            "paper3_sample_funnel.csv",
            "paper3_table1_alignment.csv",
            "paper3_status_quo_alignment.csv",
            "paper3_alignment_table.csv",
            "effective_config.yaml",
            "metadata.json",
            "run_status.json",
        ],
    )
    write_run_status(output_dir=output_dir, status="running", config_path=path, run_name=config.run_name)

    try:
        full_df = pd.read_csv(config.data.path)
        funnel_df = _build_funnel(full_df=full_df, config=config)
        funnel_df.to_csv(output_dir / "paper3_sample_funnel.csv", index=False)

        base_df = full_df.loc[full_df[config.data.sample_filter_col].astype(bool)].copy()
        strict_df = apply_sample_mode(df=base_df, config=config.data)

        strict_dataset = build_paper3_dataset_from_frame(
            df=strict_df,
            config=config.data,
            children_cap=config.policy.children_cap,
        )
        _build_table1_alignment(config=config, dataset=strict_dataset).to_csv(
            output_dir / "paper3_table1_alignment.csv", index=False
        )
        _build_status_quo_alignment(config=config, full_df=full_df, dataset=strict_dataset).to_csv(
            output_dir / "paper3_status_quo_alignment.csv", index=False
        )
        _build_alignment_summary(config=config, funnel_df=funnel_df, dataset=strict_dataset).to_csv(
            output_dir / "paper3_alignment_table.csv", index=False
        )
        _save_alignment_metadata(
            output_dir=output_dir,
            raw_config=raw_config,
            config_path=path,
            config=config,
            strict_dataset=strict_dataset,
        )
        write_run_status(output_dir=output_dir, status="complete", config_path=path, run_name=config.run_name)
    except Exception as exc:
        write_run_status(
            output_dir=output_dir,
            status="failed",
            config_path=path,
            run_name=config.run_name,
            error=str(exc),
        )
        raise
    return output_dir


def _build_funnel(*, full_df: pd.DataFrame, config) -> pd.DataFrame:
    rows = [{"stage": "all_rows", "n": int(len(full_df))}]
    sample_df = full_df.loc[full_df[config.data.sample_filter_col].astype(bool)].copy()
    rows.append({"stage": config.data.sample_filter_col, "n": int(len(sample_df))})
    if config.data.strict_children_source_col and config.data.strict_children_source_col in sample_df.columns:
        rows.append(
            {
                "stage": f"{config.data.strict_children_source_col}_notna",
                "n": int(sample_df[config.data.strict_children_source_col].notna().sum()),
            }
        )
    strict_df = apply_sample_mode(df=sample_df, config=config.data)
    rows.append({"stage": f"{config.data.sample_mode}_sample", "n": int(len(strict_df))})
    rows.append(
        {
            "stage": "children_0_1_2plus",
            "n": int(strict_df[config.data.children_col].notna().sum()),
        }
    )
    return pd.DataFrame(rows)


def _build_table1_alignment(*, config, dataset) -> pd.DataFrame:
    df = dataset.data.copy()
    df["benefit_hat"] = dataset.benefit_hat
    df["cost_hat"] = dataset.cost_hat
    rows = []
    for group in sorted(df["children_group"].unique()):
        sub = df.loc[df["children_group"] == group]
        rows.append(
            {
                "group": "2+" if group == config.policy.children_cap else str(int(group)),
                "sample_size": int(len(sub)),
                "benefit_hat_mean": float(sub["benefit_hat"].mean()),
                "cost_hat_mean": float(sub["cost_hat"].mean()),
            }
        )
    rows.append(
        {
            "group": "Full sample",
            "sample_size": int(len(df)),
            "benefit_hat_mean": float(df["benefit_hat"].mean()),
            "cost_hat_mean": float(df["cost_hat"].mean()),
        }
    )
    return pd.DataFrame(rows)


def _build_status_quo_alignment(*, config, full_df: pd.DataFrame, dataset) -> pd.DataFrame:
    income_full = full_df[config.data.income_col]
    income_base = dataset.data[config.data.income_col]
    elig_full = income_full.le(config.policy.status_quo_threshold).fillna(False)
    elig_strict = income_base.le(config.policy.status_quo_threshold).fillna(False)
    rows = [
        {
            "sample": "full_processed",
            "n": int(len(full_df)),
            "eligible_n": int(elig_full.sum()),
            "enrollment_rate_status_quo": float(full_df.loc[elig_full, config.data.enrollment_col].mean()),
            "status_quo_budget_calibration_3300": float(
                np.mean(
                    full_df[config.data.enrollment_col].fillna(0).to_numpy(dtype=float)
                    * float(config.data.cost_per_enrollee)
                    * elig_full.to_numpy(dtype=float)
                )
            ),
        },
        {
            "sample": config.data.sample_filter_col,
            "n": int(len(dataset.data)),
            "eligible_n": int(elig_strict.sum()),
            "enrollment_rate_status_quo": float(dataset.data.loc[elig_strict, config.data.enrollment_col].mean()),
            "raw_spending_cost_status_quo": float(np.mean(dataset.cost_main_observed * elig_strict.to_numpy(dtype=float))),
            "aipw_spending_cost_status_quo": float(np.mean(dataset.cost_hat * elig_strict.to_numpy(dtype=float))),
            "status_quo_budget_calibration_3300": float(
                np.mean(
                    dataset.data[config.data.enrollment_col].to_numpy(dtype=float)
                    * float(config.data.cost_per_enrollee)
                    * elig_strict.to_numpy(dtype=float)
                )
            ),
        },
    ]
    return pd.DataFrame(rows)


def _build_alignment_summary(*, config, funnel_df: pd.DataFrame, dataset) -> pd.DataFrame:
    strict_n = int(len(dataset.data))
    summary = [
        {"metric": "paper_target_sample_n", "value": 10135.0},
        {"metric": "current_strict_sample_n", "value": float(strict_n)},
        {"metric": "paper_target_budget_k", "value": 1377.0},
        {"metric": "current_children_cap", "value": float(config.policy.children_cap)},
        {"metric": "sample_gap_vs_paper", "value": float(strict_n - 10135)},
        {"metric": "paper_target_table1_cost_full_sample", "value": 1776.0},
        {"metric": "current_table1_cost_full_sample", "value": float(np.mean(dataset.cost_hat))},
        {"metric": "table1_cost_gap_vs_paper", "value": float(np.mean(dataset.cost_hat) - 1776.0)},
    ]
    summary.extend(
        {"metric": f"funnel_{row.stage}", "value": float(row.n)}
        for row in funnel_df.itertuples(index=False)
    )
    return pd.DataFrame(summary)


def _save_alignment_metadata(
    *,
    output_dir: Path,
    raw_config: dict,
    config_path: str | Path,
    config,
    strict_dataset,
) -> None:
    metadata = build_base_metadata(
        config_path=config_path,
        package_names=["numpy", "pandas", "PyYAML"],
    )
    metadata.update(
        {
            "sample_mode": config.data.sample_mode,
            "strict_children_source_col": config.data.strict_children_source_col,
            "strict_sample_size": len(strict_dataset.data),
            "status_quo_threshold": config.policy.status_quo_threshold,
            "cost_definition_main": config.data.cost_col_main,
            "cost_definition_alt": config.data.alt_cost_col,
        }
    )
    write_effective_config_and_metadata(output_dir=output_dir, raw_config=raw_config, metadata=metadata)

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "thesis_exports"

METHOD_LABELS = {
    "ignore_cost": "Ignore cost",
    "direct_ratio": "Direct ratio",
    "linear_parametric": "Linear parametric",
    "instrumental_forest": "Instrumental forest",
    "direct_roi_paper2": "Direct ROI",
    "gbt_ignore_cost": "GBT ignore cost",
    "gbt_direct_ratio": "GBT direct ratio",
    "gbt_direct_roi": "GBT direct ROI",
}

METHOD_COLORS = {
    "ignore_cost": "#777777",
    "direct_ratio": "#D55E00",
    "linear_parametric": "#0072B2",
    "instrumental_forest": "#009E73",
    "direct_roi_paper2": "#CC79A7",
    "gbt_ignore_cost": "#777777",
    "gbt_direct_ratio": "#D55E00",
    "gbt_direct_roi": "#CC79A7",
}

METHOD_ORDER = [
    "ignore_cost",
    "direct_ratio",
    "linear_parametric",
    "instrumental_forest",
    "direct_roi_paper2",
    "gbt_ignore_cost",
    "gbt_direct_ratio",
    "gbt_direct_roi",
]

RULE_LABELS = {
    "sample_analog": "Sample analog",
    "modified_sample_analog": "Modified",
    "tradeoff": "Trade-off",
    "status_quo_138": "Status quo",
}

RULE_COLORS = {
    "sample_analog": "#D55E00",
    "modified_sample_analog": "#0072B2",
    "tradeoff": "#009E73",
    "status_quo_138": "#777777",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export thesis-ready tables and figures.")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    output_dir = args.output_dir
    figures_dir = output_dir / "figures"
    figures_png_dir = output_dir / "figures_png"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures_png_dir.mkdir(parents=True, exist_ok=True)
    _remove_obsolete_exports(output_dir=output_dir, figures_dir=figures_dir, figures_png_dir=figures_png_dir)

    manifest = pd.read_csv(args.reports_dir / "current_run_manifest.csv")
    _require_audit_approved(manifest)
    current_manifest = _current_required_manifest(manifest)
    current_manifest.to_csv(output_dir / "audit_manifest_current.csv", index=False)
    _export_manifest_table(current_manifest, output_dir)
    _export_data_hashes(current_manifest, output_dir)
    _export_environment_report(output_dir)

    _export_dataset_summary(args.runs_dir, current_manifest, output_dir)
    _export_paper1(args.runs_dir, output_dir)
    _export_paper2(args.runs_dir, output_dir)
    _export_paper3(args.runs_dir, output_dir)
    _export_figures(args.runs_dir, output_dir, figures_dir, figures_png_dir)

    print(f"Wrote thesis exports to {output_dir}")


def _remove_obsolete_exports(*, output_dir: Path, figures_dir: Path, figures_png_dir: Path) -> None:
    obsolete_files = [
        output_dir / "table_paper2_aucc.csv",
        output_dir / "table_paper2_aucc.tex",
        output_dir / "table_paper2_multiseed.csv",
        output_dir / "table_paper2_multiseed.tex",
        output_dir / "table_paper3_robustness.csv",
        output_dir / "table_paper3_robustness.tex",
        output_dir / "table_paper3_robustness_budget.tex",
        output_dir / "table_paper3_robustness_estimates.tex",
        output_dir / "table_paper3_robustness_thresholds.tex",
        output_dir / "table_paper3_robustness_welfare_budget.tex",
        figures_dir / "figure_paper2_aucc_cost_curve.pdf",
        figures_dir / "figure_paper2_aucc_cost_curve.png",
        figures_png_dir / "figure_paper2_aucc_cost_curve.png",
    ]
    for path in obsolete_files:
        if path.exists():
            path.unlink()


def _current_required_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    return manifest.loc[manifest["role"].isin(["primary", "robustness", "diagnostic"])].copy()


def _require_audit_approved(manifest: pd.DataFrame) -> None:
    required = manifest.loc[manifest["role"].isin(["primary", "robustness", "diagnostic"])].copy()
    bad = required.loc[~required["is_current_usable"].astype(bool)]
    if not bad.empty:
        cols = ["run_name", "role", "status", "stale_reason", "missing_files"]
        raise SystemExit("Audit is not clean:\n" + bad.loc[:, cols].to_string(index=False))


def _export_manifest_table(manifest: pd.DataFrame, output_dir: Path) -> None:
    required = manifest.loc[manifest["role"].isin(["primary", "robustness", "diagnostic"])].copy()
    required = required.sort_values(["role", "run_name"], kind="mergesort")
    table = required.loc[
        :,
        [
            "run_name",
            "role",
            "status",
            "config_match",
            "source_match",
            "data_match",
            "stale_reason",
        ],
    ].copy()
    table.to_csv(output_dir / "table_run_manifest.csv", index=False)
    rows = [
        [
            row.run_name,
            row.role,
            row.status,
            _bool_label(row.config_match),
            _bool_label(row.source_match),
            _bool_label(row.data_match),
            row.stale_reason if isinstance(row.stale_reason, str) and row.stale_reason else "none",
        ]
        for row in table.itertuples(index=False)
    ]
    _write_latex_table(
        output_dir / "table_run_manifest.tex",
        headers=["Run", "Role", "Status", "Config", "Source", "Data", "Stale reason"],
        rows=rows,
        align="lllcccl",
        resize=True,
    )


def _export_data_hashes(manifest: pd.DataFrame, output_dir: Path) -> None:
    rows = (
        manifest.loc[
            manifest["role"].isin(["primary", "robustness", "diagnostic"])
            & manifest["data_path"].notna()
            & (manifest["data_path"] != ""),
            ["data_path", "data_sha256"],
        ]
        .drop_duplicates()
        .sort_values("data_path")
    )
    rows.to_csv(output_dir / "data_hashes.csv", index=False)
    table_rows = [
        [Path(row.data_path).name, _short_hash(row.data_sha256), row.data_path]
        for row in rows.itertuples(index=False)
    ]
    _write_latex_table(
        output_dir / "table_data_hashes.tex",
        headers=["Data file", "SHA256", "Path"],
        rows=table_rows,
        align="lll",
        resize=True,
    )


def _export_environment_report(output_dir: Path) -> None:
    payload = {
        "environment_setup": "uv sync --extra dev --extra r --extra gbt completed",
        "R": "R 4.5.3 available via R.exe/Rscript.exe",
        "rpy2": "3.6.7 available",
        "grf": "2.6.1 available",
        "lightgbm": "4.6.0 available",
        "skipped_methods": "none",
        "notes": "Torch reported CUDA unavailable during neural Criteo runs; runs completed on CPU.",
    }
    (output_dir / "environment_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _export_dataset_summary(runs_dir: Path, manifest: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    specs = [
        ("Paper 1 Rx", runs_dir / "paper1_ohie_rx", "Lift/QINI", "status: audit-approved"),
        ("Paper 1 Doc", runs_dir / "paper1_ohie_doc", "Lift/QINI", "status: audit-approved"),
        ("Paper 2 full-data GBT", runs_dir / "paper2_criteo_full_gbt", "AUCC", "status: audit-approved"),
        ("Paper 3 main", runs_dir / "paper3_ohie_ewm", "Welfare/Budget", "status: audit-approved"),
    ]
    manifest_by_run = manifest.set_index("run_name")
    for label, run_dir, metric, status in specs:
        run_name = run_dir.name
        diag = _diag_map(run_dir / ("paper3_diagnostics.csv" if run_name.startswith("paper3") else "experiment_diagnostics.csv"))
        metadata = _read_json(run_dir / "metadata.json")
        if run_name.startswith("paper3"):
            n = diag.get("n_obs", "")
            train_n = "--"
            test_n = "--"
            treatment = diag.get("treatment_rate", "")
            outcome_effect = diag.get("benefit_hat_mean", "")
            cost_effect = diag.get("cost_hat_mean", "")
            propensity = f"{_fmt(diag.get('propensity_min'))}--{_fmt(diag.get('propensity_max'))}"
            budget_mode = f"{metadata.get('budget_source', '')}; effective {_fmt(metadata.get('effective_budget'), 1)}"
            bootstrap = metadata.get("bootstrap_mode", diag.get("bootstrap_mode", ""))
        else:
            n = _safe_float(diag.get("train.n", 0)) + _safe_float(diag.get("test.n", 0))
            train_n = diag.get("train.n", "")
            test_n = diag.get("test.n", "")
            treatment = diag.get("test.treatment_rate", diag.get("train.treatment_rate", ""))
            outcome_effect = diag.get("test.ipw_ate_outcome", diag.get("train.ipw_ate_outcome", ""))
            cost_effect = diag.get("test.ipw_ate_cost", diag.get("train.ipw_ate_cost", ""))
            propensity = f"{_fmt(diag.get('test.propensity_min'))}--{_fmt(diag.get('test.propensity_max'))}"
            budget_mode = diag.get("evaluation.budget_targets", "")
            if isinstance(budget_mode, str) and "," in budget_mode:
                budget_mode = f"{diag.get('evaluation.budget_count')} budget points"
            bootstrap = _bootstrap_label(diag)
        data_hash = ""
        if run_name in manifest_by_run.index:
            data_hash = _short_hash(manifest_by_run.loc[run_name, "data_sha256"])
        rows.append(
            {
                "experiment": label,
                "dataset": "Criteo" if "criteo" in run_name else "OHIE",
                "sample_size": n,
                "train_n": train_n,
                "test_n": test_n,
                "treatment_rate": treatment,
                "outcome_ate_or_score": outcome_effect,
                "cost_ate_or_score": cost_effect,
                "propensity_range": propensity,
                "budget_mode": budget_mode,
                "bootstrap_mode": bootstrap,
                "main_metric": metric,
                "data_sha256": data_hash,
                "status": status,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "table_dataset_summary.csv", index=False)
    table_rows = [
        [
            row.experiment,
            row.dataset,
            _fmt(row.sample_size, 0),
            _fmt(row.train_n, 0) if row.train_n != "--" else "--",
            _fmt(row.test_n, 0) if row.test_n != "--" else "--",
            _fmt(row.treatment_rate, 3),
            _fmt(row.outcome_ate_or_score, 4),
            _fmt(row.cost_ate_or_score, 4),
            row.propensity_range,
            row.bootstrap_mode,
            row.status,
        ]
        for row in df.itertuples(index=False)
    ]
    _write_latex_table(
        output_dir / "table_dataset_summary.tex",
        headers=[
            "Experiment",
            "Dataset",
            "N",
            "Train",
            "Test",
            "Treat.",
            "Outcome",
            "Cost",
            "Propensity",
            "Bootstrap",
            "Status",
        ],
        rows=table_rows,
        align="llrrrrrrlll",
        resize=True,
    )


def _export_paper1(runs_dir: Path, output_dir: Path) -> None:
    for suffix, run_name in [("rx", "paper1_ohie_rx"), ("doc", "paper1_ohie_doc")]:
        run_dir = runs_dir / run_name
        metrics = pd.read_csv(run_dir / "metrics.csv")
        boot = pd.read_csv(run_dir / "bootstrap_metrics.csv")
        df = metrics.merge(boot, on=["method", "budget"], how="left")
        df = _method_sort(df)
        df.to_csv(output_dir / f"table_paper1_{suffix}.csv", index=False)
        rows = []
        for row in df.itertuples(index=False):
            rows.append(
                [
                    METHOD_LABELS.get(row.method, row.method),
                    _fmt(row.q_value, 4),
                    _fmt(row.uniform_value, 4),
                    _fmt(row.lift, 4),
                    _ci(row.lift_ci_lower, row.lift_ci_upper, 4),
                    _fmt(row.treat_fraction, 3),
                    _fmt(row.spent_cost, 3),
                    _fmt(row.budget_selection_cost, 3),
                ]
            )
        _write_latex_table(
            output_dir / f"table_paper1_{suffix}.tex",
            headers=["Method", "Q-value", "Uniform", "Lift", "Lift 95\\% CI", "Treat frac.", "Spent", "Sel. cost"],
            rows=rows,
            align="lrrrrrrr",
            resize=True,
        )


def _export_paper2(runs_dir: Path, output_dir: Path) -> None:
    full_gbt = _paper2_one_row_per_method(runs_dir / "paper2_criteo_full_gbt")
    full_gbt.to_csv(output_dir / "table_paper2_full_gbt.csv", index=False)
    rows = [
        [
            METHOD_LABELS.get(row.method, row.method),
            _fmt(row.aucc, 3),
            _fmt(row.best_budget, 5),
            _fmt(row.best_lift, 5),
            _fmt(row.best_treat_fraction, 3),
            _fmt(row.best_spent_cost, 5),
        ]
        for row in full_gbt.itertuples(index=False)
    ]
    _write_latex_table(
        output_dir / "table_paper2_full_gbt.tex",
        headers=["Method", "AUCC", "Best budget", "Best lift", "Treat frac.", "Spent"],
        rows=rows,
        align="lrrrrr",
        resize=True,
    )


def _paper2_one_row_per_method(run_dir: Path) -> pd.DataFrame:
    metrics = pd.read_csv(run_dir / "metrics.csv")
    rows = []
    for method, group in metrics.groupby("method", sort=False):
        best = group.loc[group["lift"].idxmax()]
        rows.append(
            {
                "method": method,
                "aucc": float(group["aucc"].iloc[0]),
                "best_budget": float(best["budget"]),
                "best_q_value": float(best["q_value"]),
                "best_lift": float(best["lift"]),
                "best_treat_fraction": float(best["treat_fraction"]),
                "best_spent_cost": float(best["spent_cost"]),
            }
        )
    return _method_sort(pd.DataFrame(rows))


def _export_paper3(runs_dir: Path, output_dir: Path) -> None:
    run_dir = runs_dir / "paper3_ohie_ewm"
    _export_paper3_selected(
        run_dir,
        output_dir,
        "table_paper3_selected",
        "table_paper3_welfare_budget",
        "table_paper3_thresholds",
    )
    _export_paper3_monte_carlo(run_dir, output_dir)
    _export_paper3_budget_note(run_dir, output_dir)


def _export_paper3_selected(
    run_dir: Path,
    output_dir: Path,
    stem: str,
    welfare_budget_stem: str,
    threshold_stem: str,
) -> None:
    main = pd.read_csv(run_dir / "paper3_main_table.csv")
    boot_path = run_dir / "paper3_bootstrap.csv"
    boot = pd.read_csv(boot_path) if boot_path.exists() else pd.DataFrame()
    diag = _diag_map(run_dir / "paper3_diagnostics.csv")
    configured_budget = _safe_float(diag.get("configured_budget", np.nan))
    effective_budget = _safe_float(diag.get("effective_budget", np.nan))
    status_quo_budget = _safe_float(diag.get("status_quo_budget_hat_main", np.nan))
    if not boot.empty:
        main = main.merge(boot, on=["rule", "budget_target"], how="left")
    main["configured_budget"] = configured_budget
    main["effective_budget"] = effective_budget
    main["status_quo_budget_hat_main"] = status_quo_budget
    main.to_csv(output_dir / f"{stem}.csv", index=False)
    rows = []
    for row in main.itertuples(index=False):
        rows.append(
            [
                RULE_LABELS.get(row.rule, row.rule),
                _fmt(row.welfare_hat, 4),
                _ci(getattr(row, "welfare_ci_lower", np.nan), getattr(row, "welfare_ci_upper", np.nan), 4),
                _fmt(row.budget_hat, 1),
                _ci(getattr(row, "budget_ci_lower", np.nan), getattr(row, "budget_ci_upper", np.nan), 1),
                _fmt(row.budget_overrun, 1),
                _fmt(row.budget_se, 1),
                _fmt_blank(row.modified_budget_bound, 1),
                _threshold(row.threshold_0),
                _threshold(row.threshold_1),
                _threshold(row.threshold_2plus),
                _fmt(configured_budget, 1),
                _fmt(effective_budget, 1),
            ]
        )
    _write_latex_table(
        output_dir / f"{stem}.tex",
        headers=[
            "Rule",
            "Welfare",
            "Welfare 95\\% CI",
            "Budget",
            "Budget 95\\% CI",
            "Overrun",
            "Budget SE",
            "Mod. bound",
            "$t_0$",
            "$t_1$",
            "$t_{2+}$",
            "Configured",
            "Effective",
        ],
        rows=rows,
        align="lrrrrrrrrrrrr",
        resize=True,
    )
    _export_paper3_split_tables(main, output_dir, stem, welfare_budget_stem, threshold_stem)


def _export_paper3_monte_carlo(run_dir: Path, output_dir: Path) -> None:
    summary_path = run_dir / "paper3_monte_carlo_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing Paper 3 Monte Carlo summary: {summary_path}")
    summary = pd.read_csv(summary_path)
    summary.to_csv(output_dir / "table_paper3_monte_carlo.csv", index=False)
    rows = []
    for row in summary.itertuples(index=False):
        modal_thresholds = (
            f"{_threshold(row.modal_threshold_0)} / "
            f"{_threshold(row.modal_threshold_1)} / "
            f"{_threshold(row.modal_threshold_2plus)}"
        )
        rows.append(
            [
                RULE_LABELS.get(row.rule, row.rule),
                _fmt(row.infeasible_rate, 3),
                _fmt(row.suboptimal_rate, 3),
                _fmt(row.avg_welfare_loss_positive, 3),
                _fmt(row.avg_budget_overrun, 1),
                modal_thresholds,
            ]
        )
    _write_latex_table(
        output_dir / "table_paper3_monte_carlo.tex",
        headers=[
            "Rule",
            "Infeasible rate",
            "Suboptimal rate",
            "Avg welfare loss",
            "Avg budget overrun",
            "Modal thresholds",
        ],
        rows=rows,
        align="lrrrrl",
        resize=False,
    )


def _export_paper3_split_tables(
    main: pd.DataFrame,
    output_dir: Path,
    stem: str,
    welfare_budget_stem: str,
    threshold_stem: str,
) -> None:
    estimate_rows = []
    threshold_rows = []
    for row in main.itertuples(index=False):
        estimate_rows.append(
            [
                RULE_LABELS.get(row.rule, row.rule),
                _fmt(row.welfare_hat, 4),
                _ci(getattr(row, "welfare_ci_lower", np.nan), getattr(row, "welfare_ci_upper", np.nan), 4),
                _fmt(row.budget_hat, 1),
                _ci(getattr(row, "budget_ci_lower", np.nan), getattr(row, "budget_ci_upper", np.nan), 1),
                _fmt(row.budget_overrun, 1),
                _fmt(row.budget_se, 1),
                _fmt_blank(row.modified_budget_bound, 1) or "--",
            ]
        )
        threshold_rows.append(
            [
                RULE_LABELS.get(row.rule, row.rule),
                _threshold(row.threshold_0),
                _threshold(row.threshold_1),
                _threshold(row.threshold_2plus),
                _fmt(row.configured_budget, 1),
                _fmt(row.effective_budget, 1),
            ]
        )
    for target in [f"{stem}_estimates", welfare_budget_stem]:
        _write_latex_table(
            output_dir / f"{target}.tex",
            headers=[
                "Rule",
                "Welfare",
                "Welfare 95\\% CI",
                "Budget",
                "Budget 95\\% CI",
                "Overrun",
                "Budget SE",
                "Mod. bound",
            ],
            rows=estimate_rows,
            align="lrrrrrrr",
            resize=False,
        )
    _write_latex_table(
        output_dir / f"{stem}_budget.tex",
        headers=[
            "Rule",
            "Welfare",
            "Welfare 95\\% CI",
            "Budget",
            "Budget 95\\% CI",
            "Overrun",
            "Budget SE",
            "Mod. bound",
        ],
        rows=estimate_rows,
        align="lrrrrrrr",
        resize=True,
    )
    for target in [f"{stem}_thresholds", threshold_stem]:
        _write_latex_table(
            output_dir / f"{target}.tex",
            headers=["Rule", "$t_0$", "$t_1$", "$t_{2+}$", "Configured budget", "Effective budget"],
            rows=threshold_rows,
            align="lrrrrr",
            resize=False,
        )


def _export_paper3_budget_note(run_dir: Path, output_dir: Path) -> None:
    metadata = _read_json(run_dir / "metadata.json")
    diag = _diag_map(run_dir / "paper3_diagnostics.csv")
    lines = [
        f"budget_source: {metadata.get('budget_source')}",
        f"configured_budget: {metadata.get('configured_budget')}",
        f"effective_budget: {metadata.get('effective_budget')}",
        f"status_quo_budget_hat_main: {diag.get('status_quo_budget_hat_main')}",
        f"bootstrap_mode: {metadata.get('bootstrap_mode')}",
    ]
    (output_dir / "paper3_budget_convention.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_figures(runs_dir: Path, output_dir: Path, figures_dir: Path, figures_png_dir: Path) -> None:
    _paper_style()
    _plot_paper1_qini(
        runs_dir / "paper1_ohie_rx",
        figures_dir / "figure_paper1_rx_qini",
        "OHIE Rx resource",
        figures_png_dir / "figure_paper1_rx_qini",
    )
    _plot_paper1_qini(
        runs_dir / "paper1_ohie_rx",
        figures_dir / "figure_paper1_rx_qini_expanded",
        "OHIE Rx resource",
        figures_png_dir / "figure_paper1_rx_qini_expanded",
    )
    _plot_paper1_qini(
        runs_dir / "paper1_ohie_doc",
        figures_dir / "figure_paper1_doc_qini",
        "OHIE outpatient resource",
        figures_png_dir / "figure_paper1_doc_qini",
    )
    _plot_paper2_cost_curve(
        runs_dir / "paper2_criteo_full_gbt",
        figures_dir / "figure_paper2_full_gbt",
        "Criteo full-data GBT cost curve",
        ["gbt_ignore_cost", "gbt_direct_ratio", "gbt_direct_roi"],
        figures_png_dir / "figure_paper2_full_gbt",
    )
    _plot_paper3_frontier(
        runs_dir / "paper3_ohie_ewm",
        figures_dir / "figure_paper3_welfare_budget_frontier",
        figures_png_dir / "figure_paper3_welfare_budget_frontier",
    )
    _plot_paper3_thresholds(
        runs_dir / "paper3_ohie_ewm",
        figures_dir / "figure_paper3_thresholds_by_children",
        figures_png_dir / "figure_paper3_thresholds_by_children",
    )
    _plot_paper3_lambda_sensitivity(
        runs_dir / "paper3_ohie_ewm",
        figures_dir / "figure_paper3_lambda_sensitivity",
        output_dir / "figure_paper3_lambda_sensitivity.csv",
        figures_png_dir / "figure_paper3_lambda_sensitivity",
    )


def _plot_paper1_qini(run_dir: Path, stem: Path, title: str, png_stem: Path | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for method in ["ignore_cost", "direct_ratio", "linear_parametric", "instrumental_forest"]:
        curve_path = run_dir / f"{method}_curve.csv"
        if not curve_path.exists():
            continue
        curve = pd.read_csv(curve_path)
        step = max(1, len(curve) // 600)
        plot_df = curve.iloc[::step]
        ax.plot(
            plot_df["budget_selection_cost"],
            plot_df["lift"],
            label=METHOD_LABELS.get(method, method),
            color=METHOD_COLORS.get(method, "#333333"),
            linewidth=1.4,
        )
    ax.axhline(0, color="#333333", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Budget-selection cost")
    ax.set_ylabel("Lift over uniform allocation")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, stem, png_stem)


def _plot_paper2_cost_curve(
    run_dir: Path,
    stem: Path,
    title: str,
    methods: list[str],
    png_stem: Path | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    metrics = pd.read_csv(run_dir / "metrics.csv")
    aucc = metrics.groupby("method")["aucc"].first().to_dict()
    for method in methods:
        curve_path = run_dir / f"{method}_curve.csv"
        if not curve_path.exists():
            continue
        curve = pd.read_csv(curve_path)
        step = max(1, len(curve) // 800)
        plot_df = curve.iloc[::step]
        label = f"{METHOD_LABELS.get(method, method)} (AUCC={aucc.get(method, np.nan):.3f})"
        ax.plot(
            plot_df["budget_selection_cost"],
            plot_df["q_value"],
            label=label,
            color=METHOD_COLORS.get(method, "#333333"),
            linewidth=1.3,
        )
    ax.axhline(0, color="#333333", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Budget-selection cost")
    ax.set_ylabel("Cumulative gain")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, stem, png_stem)


def _plot_paper3_frontier(run_dir: Path, stem: Path, png_stem: Path | None = None) -> None:
    catalog = pd.read_csv(run_dir / "policy_catalog.csv")
    selected = pd.read_csv(run_dir / "paper3_main_table.csv")
    effective_budget = float(selected["budget_target"].iloc[0])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(
        catalog["budget_hat"],
        catalog["welfare_hat"],
        s=8,
        color="#BBBBBB",
        alpha=0.5,
        label="Policy grid",
    )
    for row in selected.itertuples(index=False):
        ax.scatter(
            row.budget_hat,
            row.welfare_hat,
            s=70,
            color=RULE_COLORS.get(row.rule, "#333333"),
            edgecolor="black",
            linewidth=0.5,
            label=RULE_LABELS.get(row.rule, row.rule),
            zorder=3,
        )
    ax.axvline(effective_budget, color="#333333", linestyle="--", linewidth=1.0, label="Effective budget")
    ax.set_xlabel("Estimated budget")
    ax.set_ylabel("Estimated welfare")
    ax.set_title("OHIE EWM welfare-budget frontier")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    _save_figure(fig, stem, png_stem)


def _plot_paper3_thresholds(run_dir: Path, stem: Path, png_stem: Path | None = None) -> None:
    selected = pd.read_csv(run_dir / "paper3_main_table.csv")
    rules = ["sample_analog", "modified_sample_analog", "tradeoff", "status_quo_138"]
    groups = ["threshold_0", "threshold_1", "threshold_2plus"]
    labels = ["0 children", "1 child", "2+ children"]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    x = np.arange(len(groups))
    width = 0.18
    for i, rule in enumerate(rules):
        row = selected.loc[selected["rule"] == rule].iloc[0]
        vals = [max(0.0, float(row[col])) for col in groups]
        ax.bar(
            x + (i - 1.5) * width,
            vals,
            width=width,
            label=RULE_LABELS.get(rule, rule),
            color=RULE_COLORS.get(rule, "#333333"),
            alpha=0.85,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Income threshold (% FPL)")
    ax.set_title("Selected thresholds by children group")
    ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, stem, png_stem)


def _plot_paper3_lambda_sensitivity(
    run_dir: Path,
    stem: Path,
    csv_path: Path,
    png_stem: Path | None = None,
) -> None:
    catalog = pd.read_csv(run_dir / "policy_catalog.csv")
    selected = pd.read_csv(run_dir / "paper3_main_table.csv")
    effective_budget = float(selected["budget_target"].iloc[0])
    config = yaml.safe_load((run_dir / "effective_config.yaml").read_text(encoding="utf-8"))
    welfare_conversion = float(config["rules"].get("welfare_conversion", 60000.0))
    lambdas = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
    rows = []
    for lam in lambdas:
        penalty = (lam / welfare_conversion) * np.maximum(catalog["budget_hat"] - effective_budget, 0.0)
        values = catalog["welfare_hat"] - penalty
        row = catalog.loc[values.idxmax()].copy()
        rows.append(
            {
                "lambda": lam,
                "policy_id": int(row["policy_id"]),
                "welfare_hat": float(row["welfare_hat"]),
                "budget_hat": float(row["budget_hat"]),
                "budget_overrun": float(row["budget_hat"] - effective_budget),
                "threshold_0": float(row["threshold_0"]),
                "threshold_1": float(row["threshold_1"]),
                "threshold_2plus": float(row["threshold_2plus"]),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(csv_path, index=False)
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
    ax1.plot(out["lambda"], out["welfare_hat"], marker="o", color="#009E73", label="Welfare")
    ax1.set_xlabel("Trade-off penalty lambda")
    ax1.set_ylabel("Selected welfare")
    ax2 = ax1.twinx()
    ax2.plot(out["lambda"], out["budget_hat"], marker="s", color="#D55E00", label="Budget")
    ax2.axhline(effective_budget, color="#333333", linestyle="--", linewidth=1.0)
    ax2.set_ylabel("Selected budget")
    ax1.set_title("Trade-off rule lambda sensitivity")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, frameon=False, fontsize=8)
    _save_figure(fig, stem, png_stem)


def _method_sort(df: pd.DataFrame) -> pd.DataFrame:
    order = {method: i for i, method in enumerate(METHOD_ORDER)}
    return df.assign(_order=df["method"].map(order).fillna(999)).sort_values("_order").drop(columns="_order")


def _diag_map(path: Path) -> dict[str, object]:
    df = pd.read_csv(path)
    out: dict[str, object] = {}
    for row in df.itertuples(index=False):
        metric = str(row.metric)
        value = row.value
        out[metric] = value
        if hasattr(row, "section"):
            out[f"{row.section}.{metric}"] = value
    return out


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _bootstrap_label(diag: dict[str, object]) -> str:
    enabled = str(diag.get("evaluation.bootstrap_enabled", "False")).lower() == "true"
    if not enabled:
        return "none"
    n_boot = diag.get("evaluation.bootstrap_n", "")
    cluster = str(diag.get("evaluation.bootstrap_cluster", "False")).lower() == "true"
    return f"{'clustered ' if cluster else ''}{_fmt(n_boot, 0)} boot"


def _write_latex_table(
    path: Path,
    *,
    headers: list[str],
    rows: list[list[object]],
    align: str,
    resize: bool,
) -> None:
    lines: list[str] = []
    if resize:
        lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append(f"\\begin{{tabular}}{{{align}}}")
    lines.append("\\toprule")
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\midrule")
    for row in rows:
        lines.append(" & ".join(_latex_cell(cell) for cell in row) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if resize:
        lines.append("}%")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _latex_cell(value: object) -> str:
    text = "" if value is None else str(value)
    if text.startswith("$") and text.endswith("$"):
        return text
    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "_": "\\_",
        "#": "\\#",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _fmt(value: object, digits: int = 3) -> str:
    val = _safe_float(value, np.nan)
    if not np.isfinite(val):
        return "--"
    if digits == 0:
        return f"{val:,.0f}"
    return f"{val:,.{digits}f}"


def _fmt_blank(value: object, digits: int = 3) -> str:
    val = _safe_float(value, np.nan)
    if not np.isfinite(val):
        return ""
    return _fmt(val, digits)


def _ci(lo: object, hi: object, digits: int = 3) -> str:
    lo_val = _safe_float(lo, np.nan)
    hi_val = _safe_float(hi, np.nan)
    if not np.isfinite(lo_val) or not np.isfinite(hi_val):
        return "--"
    return f"[{_fmt(lo_val, digits)}, {_fmt(hi_val, digits)}]"


def _threshold(value: object) -> str:
    val = _safe_float(value, np.nan)
    if not np.isfinite(val):
        return "--"
    if val < 0:
        return "none"
    return _fmt(val, 0)


def _safe_float(value: object, default: float = np.nan) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _short_hash(value: object) -> str:
    text = "" if value is None else str(value)
    return text[:12] if text else ""


def _bool_label(value: object) -> str:
    return "yes" if str(value).lower() == "true" or value is True else "no"


def _paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_figure(fig: plt.Figure, stem: Path, png_stem: Path | None = None) -> None:
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"))
    if png_stem is not None:
        png_stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_stem.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Paper 1 visualization: QINI curves and lift comparison.

Corresponds to Figure 2 in "Treatment Allocation under Uncertain Costs" (Sun et al.).

Usage:
    uv run stat-paper-viz-1 --run-dir runs/ohie_rx_baselines --output-dir figures/paper1/
    uv run stat-paper-viz-1 --run-dir-rx runs/ohie_rx_baselines --run-dir-doc runs/ohie_doc_baselines --output-dir figures/paper1/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from visualization.common.style import (
    METHOD_COLORS,
    METHOD_LABELS,
    apply_paper_style,
    load_bootstrap_metrics,
    load_curves,
)


def plot_qini_curves(
    run_dir_rx: Path | None,
    run_dir_doc: Path | None,
    output_dir: Path,
) -> None:
    """Generate QINI curve plots for Paper 1.

    If both rx and doc run dirs are provided, creates a two-panel figure.
    Otherwise creates a single-panel figure for whichever is available.
    """
    apply_paper_style()

    panels: list[tuple[str, Path | None]] = []
    if run_dir_rx is not None:
        panels.append(("Prescription Drug Cost", run_dir_rx))
    if run_dir_doc is not None:
        panels.append(("Outpatient Visit Cost", run_dir_doc))

    if not panels:
        raise ValueError("At least one of --run-dir-rx or --run-dir-doc must be provided")

    if len(panels) == 2:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(7, 5))
        axes = [axes]

    for ax, (title, run_dir) in zip(axes, panels):
        curves = load_curves(run_dir)
        bootstrap = load_bootstrap_metrics(run_dir)

        for method_name, curve_df in curves.items():
            color = METHOD_COLORS.get(method_name, "#333333")
            label = METHOD_LABELS.get(method_name, method_name)

            # Subsample for cleaner plotting (every 10th point)
            step = max(1, len(curve_df) // 500)
            df_plot = curve_df.iloc[::step]
            y_values = (
                df_plot["lift"]
                if "lift" in df_plot.columns
                else df_plot["q_value"] - df_plot["uniform_value"]
            )

            ax.plot(
                df_plot["cumulative_cost"],
                y_values,
                color=color,
                label=label,
                linewidth=1.5,
            )

        # Add diagonal reference line (random allocation)
        if curves:
            sample_curve = next(iter(curves.values()))
            max_cost = sample_curve["cumulative_cost"].max()
            if max_cost > 0:
                ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--", alpha=0.3)

        ax.set_xlabel("Cumulative Cost (Budget Spent)")
        ax.set_ylabel("QINI (Lift over Random)")
        ax.set_title(title)
        ax.legend(loc="upper left")

    fig.suptitle("Paper 1: QINI Curves on OHIE", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "qini_curves.png")
    fig.savefig(output_dir / "qini_curves.pdf")
    plt.close(fig)
    print(f"Saved QINI curves to {output_dir}/qini_curves.png")


def plot_lift_comparison(
    run_dirs: list[Path],
    labels: list[str],
    output_dir: Path,
    budget: float = 1.0,
) -> None:
    """Generate lift comparison bar chart across multiple run directories."""
    apply_paper_style()

    fig, ax = plt.subplots(figsize=(8, 5))

    all_methods: list[str] = []
    all_lifts: list[float] = []
    all_cis: list[tuple[float, float]] = []
    all_run_labels: list[str] = []

    for run_dir, run_label in zip(run_dirs, labels):
        bootstrap = load_bootstrap_metrics(run_dir)
        if bootstrap is None:
            # Fall back to metrics.csv
            from visualization.common.style import load_metrics
            metrics = load_metrics(run_dir)
            budget_metrics = metrics[metrics["budget"] == budget]
            for _, row in budget_metrics.iterrows():
                all_methods.append(row["method"])
                all_lifts.append(row["lift"])
                all_cis.append((row["lift"], row["lift"]))  # no CI
                all_run_labels.append(run_label)
        else:
            budget_bootstrap = bootstrap[bootstrap["budget"] == budget]
            for _, row in budget_bootstrap.iterrows():
                all_methods.append(row["method"])
                all_lifts.append(row["lift_mean"])
                all_cis.append((row["lift_ci_lower"], row["lift_ci_upper"]))
                all_run_labels.append(run_label)

    if not all_methods:
        print("No lift data found at the specified budget.")
        return

    # Unique method names in display order
    display_order = ["ignore_cost", "direct_ratio", "linear_parametric", "instrumental_forest"]
    unique_methods = [m for m in display_order if m in all_methods]
    remaining = [m for m in all_methods if m not in display_order]
    # deduplicate remaining while preserving order
    seen = set(display_order)
    for m in remaining:
        if m not in seen:
            unique_methods.append(m)
            seen.add(m)

    n_methods = len(unique_methods)
    n_runs = len(run_dirs)
    x = np.arange(n_methods)
    width = 0.8 / max(n_runs, 1)
    offsets = np.arange(n_runs) - (n_runs - 1) * width / 2

    for i, run_label in enumerate(labels):
        run_lifts = []
        run_errs = []
        for method in unique_methods:
            # Find matching entry
            idx = None
            for j, (m, rl) in enumerate(zip(all_methods, all_run_labels)):
                if m == method and rl == run_label:
                    idx = j
                    break
            if idx is not None:
                run_lifts.append(all_lifts[idx])
                ci = all_cis[idx]
                err_lo = all_lifts[idx] - ci[0]
                err_hi = ci[1] - all_lifts[idx]
                run_errs.append(([err_lo], [err_hi]))
            else:
                run_lifts.append(0.0)
                run_errs.append(([0.0], [0.0]))

        color_map = {m: METHOD_COLORS.get(m, "#333333") for m in unique_methods}
        bar_colors = [color_map[m] for m in unique_methods]
        ax.bar(
            x + offsets[i],
            run_lifts,
            width * 0.9,
            label=run_label,
            alpha=0.85,
        )
        # Add error bars if available
        yerr_lo = [e[0][0] for e in run_errs]
        yerr_hi = [e[1][0] for e in run_errs]
        if any(l > 0 or h > 0 for l, h in zip(yerr_lo, yerr_hi)):
            ax.errorbar(
                x + offsets[i], run_lifts,
                yerr=[yerr_lo, yerr_hi],
                fmt="none",
                color="black",
                capsize=3,
                linewidth=1,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in unique_methods], rotation=15, ha="right")
    ax.set_ylabel(f"Lift at budget={budget}")
    ax.set_title(f"Paper 1: Lift Comparison (budget={budget})")
    if n_runs > 1:
        ax.legend()

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "lift_comparison.png")
    fig.savefig(output_dir / "lift_comparison.pdf")
    plt.close(fig)
    print(f"Saved lift comparison to {output_dir}/lift_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 1 visualization")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="Single run directory (shortcut for --run-dir-rx)")
    parser.add_argument("--run-dir-rx", type=str, default=None,
                        help="OHIE Rx cost run directory")
    parser.add_argument("--run-dir-doc", type=str, default=None,
                        help="OHIE Doc cost run directory")
    parser.add_argument("--output-dir", type=str, default="figures/paper1",
                        help="Output directory for figures")
    parser.add_argument("--budget", type=float, default=1.0,
                        help="Budget level for lift comparison")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve run directories
    run_dir_rx = Path(args.run_dir_rx) if args.run_dir_rx else (Path(args.run_dir) if args.run_dir else None)
    run_dir_doc = Path(args.run_dir_doc) if args.run_dir_doc else None

    # QINI curves
    if run_dir_rx is not None or run_dir_doc is not None:
        plot_qini_curves(run_dir_rx, run_dir_doc, output_dir)

    # Lift comparison
    lift_dirs: list[Path] = []
    lift_labels: list[str] = []
    if run_dir_rx is not None:
        lift_dirs.append(run_dir_rx)
        lift_labels.append("Rx Cost")
    if run_dir_doc is not None:
        lift_dirs.append(run_dir_doc)
        lift_labels.append("Doc Cost")
    if lift_dirs:
        plot_lift_comparison(lift_dirs, lift_labels, output_dir, budget=args.budget)

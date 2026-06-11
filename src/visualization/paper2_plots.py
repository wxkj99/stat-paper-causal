"""Paper 2 visualization: AUCC comparison and QINI curves.

The default experiment is a cross-paper unified benchmark, not a full
reproduction of every Zhou et al. baseline.

Usage:
    uv run stat-paper-viz-2 --run-dir runs/paper2_criteo_small --output-dir figures/paper2/
    uv run stat-paper-viz-2 --run-dirs runs/paper2_criteo_s42,runs/paper2_criteo_s123,... --output-dir figures/paper2/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.common.style import (
    METHOD_COLORS,
    METHOD_LABELS,
    apply_paper_style,
    load_curves,
    load_metrics,
)


def plot_aucc_comparison(
    run_dirs: list[Path],
    output_dir: Path,
    budget: float | None = None,
) -> None:
    """Generate AUCC comparison bar chart across multiple seed runs.

    If multiple run_dirs are provided, shows mean ± std across seeds.
    """
    apply_paper_style()

    # Collect AUCC from each run at the specified budget (or max budget)
    method_auccs: dict[str, list[float]] = {}

    for run_dir in run_dirs:
        metrics = load_metrics(run_dir)
        if budget is not None:
            budget_metrics = metrics[metrics["budget"] == budget]
        else:
            # Use the maximum budget row per method
            budget_metrics = metrics.loc[metrics.groupby("method")["budget"].idxmax()]

        for _, row in budget_metrics.iterrows():
            method = row["method"]
            aucc = row["aucc"]
            method_auccs.setdefault(method, []).append(aucc)

    if not method_auccs:
        print("No AUCC data found.")
        return

    # Display order
    display_order = ["ignore_cost", "direct_ratio", "linear_parametric", "direct_roi_paper2"]
    methods = [m for m in display_order if m in method_auccs]
    remaining = [m for m in method_auccs if m not in display_order]
    seen = set(display_order)
    for m in remaining:
        if m not in seen:
            methods.append(m)
            seen.add(m)

    means = [np.mean(method_auccs[m]) for m in methods]
    stds = [np.std(method_auccs[m], ddof=1) if len(method_auccs[m]) > 1 else 0.0 for m in methods]
    colors = [METHOD_COLORS.get(m, "#333333") for m in methods]
    labels = [METHOD_LABELS.get(m, m) for m in methods]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(methods))
    bars = ax.bar(x, means, color=colors, alpha=0.85, width=0.6)

    # Error bars
    for i, (bar, std) in enumerate(zip(bars, stds)):
        if std > 0:
            ax.errorbar(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        yerr=std, fmt="none", color="black", capsize=4, linewidth=1)

    # Value labels on bars
    for bar, mean_val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{mean_val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("AUCC")
    n_seeds = len(run_dirs)
    title_suffix = f" ({n_seeds} seeds)" if n_seeds > 1 else ""
    ax.set_title(f"Paper 2: Unified AUCC Comparison on CRITEO{title_suffix}")

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "aucc_comparison.png")
    fig.savefig(output_dir / "aucc_comparison.pdf")
    plt.close(fig)
    print(f"Saved AUCC comparison to {output_dir}/aucc_comparison.png")


def plot_qini_curves_paper2(
    run_dir: Path,
    output_dir: Path,
) -> None:
    """Generate QINI curve comparison for Paper 2."""
    apply_paper_style()

    curves = load_curves(run_dir)
    if not curves:
        print("No curve data found.")
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))

    display_order = ["ignore_cost", "direct_ratio", "linear_parametric", "direct_roi_paper2"]
    plotted = set()

    for method_name in display_order:
        if method_name not in curves:
            continue
        curve_df = curves[method_name]
        color = METHOD_COLORS.get(method_name, "#333333")
        label = METHOD_LABELS.get(method_name, method_name)

        step = max(1, len(curve_df) // 500)
        df_plot = curve_df.iloc[::step]

        ax.plot(
            df_plot["cumulative_cost"],
            df_plot["q_value"],
            color=color,
            label=label,
            linewidth=1.5,
        )
        plotted.add(method_name)

    # Plot any remaining methods not in display_order
    for method_name, curve_df in curves.items():
        if method_name in plotted:
            continue
        step = max(1, len(curve_df) // 500)
        df_plot = curve_df.iloc[::step]
        ax.plot(df_plot["cumulative_cost"], df_plot["q_value"],
                color="#333333", label=method_name, linewidth=1.5, linestyle="--")

    ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--", alpha=0.3)
    ax.set_xlabel("Cumulative Cost (Budget Spent)")
    ax.set_ylabel("Q-value (Cumulative Gain)")
    ax.set_title("Paper 2: Unified QINI Curves on CRITEO")
    ax.legend(loc="best")

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "qini_curves.png")
    fig.savefig(output_dir / "qini_curves.pdf")
    plt.close(fig)
    print(f"Saved QINI curves to {output_dir}/qini_curves.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 2 visualization")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="Single run directory for QINI curves")
    parser.add_argument("--run-dirs", type=str, default=None,
                        help="Comma-separated run directories for AUCC comparison (multi-seed)")
    parser.add_argument("--output-dir", type=str, default="figures/paper2",
                        help="Output directory for figures")
    parser.add_argument("--budget", type=float, default=None,
                        help="Budget level for AUCC extraction (default: max budget)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse multi-seed run directories
    multi_dirs: list[Path] = []
    if args.run_dirs:
        multi_dirs = [Path(d.strip()) for d in args.run_dirs.split(",")]
    elif args.run_dir:
        multi_dirs = [Path(args.run_dir)]

    # AUCC comparison
    if multi_dirs:
        plot_aucc_comparison(multi_dirs, output_dir, budget=args.budget)

    # QINI curves (use first run dir or --run-dir)
    qini_dir = Path(args.run_dir) if args.run_dir else (multi_dirs[0] if multi_dirs else None)
    if qini_dir is not None:
        plot_qini_curves_paper2(qini_dir, output_dir)

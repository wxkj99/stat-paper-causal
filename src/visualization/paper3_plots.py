"""Paper 3 visualization: policy threshold and welfare comparison.

Corresponds to Figure 3 in "Empirical Welfare Maximization with Constraints" (Sun).

Usage:
    uv run stat-paper-viz-3 --run-dir runs/paper3_ohie_ewm --output-dir figures/paper3/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.common.style import (
    RULE_COLORS,
    RULE_LABELS,
    apply_paper_style,
)


def load_paper3_data(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Load Paper 3 output files."""
    policy_plot = pd.read_csv(run_dir / "paper3_policy_plot.csv")
    main_table = None
    if (run_dir / "paper3_main_table.csv").exists():
        main_table = pd.read_csv(run_dir / "paper3_main_table.csv")
    bootstrap = None
    if (run_dir / "paper3_bootstrap.csv").exists():
        bootstrap = pd.read_csv(run_dir / "paper3_bootstrap.csv")
    return policy_plot, main_table, bootstrap


def plot_policy_thresholds(
    run_dir: Path,
    output_dir: Path,
) -> None:
    """Plot income thresholds by children group for each rule (Figure 3 in paper)."""
    apply_paper_style()

    policy_plot, _, _ = load_paper3_data(run_dir)

    rules = ["sample_analog", "modified_sample_analog", "tradeoff"]
    groups = policy_plot["children_group"].sort_values().unique()

    fig, axes = plt.subplots(1, len(rules), figsize=(5 * len(rules), 5), sharey=True)

    for ax, rule in zip(axes, rules):
        rule_data = policy_plot[policy_plot["rule"] == rule]
        color = RULE_COLORS.get(rule, "#333333")
        label = RULE_LABELS.get(rule, rule)

        y_positions = np.arange(len(groups))
        thresholds = []
        status_quo_thresholds = []

        for y, group in zip(y_positions, groups):
            group_data = rule_data[rule_data["children_group"] == group]
            if len(group_data) == 0:
                thresholds.append(0)
                status_quo_thresholds.append(0)
                continue
            thresholds.append(group_data["threshold"].values[0])
            status_quo_thresholds.append(group_data["status_quo_threshold"].values[0])

        # Plot selected thresholds
        bars = ax.barh(
            y_positions, thresholds,
            color=color, alpha=0.7, height=0.5, label=f"{label} Threshold",
        )

        # Plot status quo as dashed line
        for y, sq in zip(y_positions, status_quo_thresholds):
            ax.plot([sq, sq], [y - 0.3, y + 0.3], color="black", linewidth=2, linestyle="--", alpha=0.7)

        # Group labels
        group_labels = []
        for group in groups:
            group_data = policy_plot[(policy_plot["children_group"] == group)]
            n = group_data["sample_size"].values[0] if len(group_data) > 0 else 0
            group_labels.append(f"{int(group)} children\n(n={n:,})")

        ax.set_yticks(y_positions)
        ax.set_yticklabels(group_labels)
        ax.set_xlabel("Income Threshold (% FPL)")
        ax.set_title(label)

        # Add value labels
        for bar_obj, val in zip(bars, thresholds):
            if val > 0:
                ax.text(val + 5, bar_obj.get_y() + bar_obj.get_height() / 2,
                        f"{val:.0f}%", va="center", fontsize=9)

    # Status quo legend (add manually)
    axes[-1].plot([], [], color="black", linewidth=2, linestyle="--", alpha=0.7, label="Status Quo (138%)")
    axes[-1].legend(fontsize=9, loc="lower right")

    fig.suptitle("Paper 3: Medicaid Expansion Policy Selection (OHIE)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "policy_thresholds.png")
    fig.savefig(output_dir / "policy_thresholds.pdf")
    plt.close(fig)
    print(f"Saved policy thresholds to {output_dir}/policy_thresholds.png")


def plot_welfare_budget_comparison(
    run_dir: Path,
    output_dir: Path,
) -> None:
    """Plot welfare and budget comparison across rules."""
    apply_paper_style()

    _, main_table, bootstrap = load_paper3_data(run_dir)

    # Use main_table if available, otherwise use bootstrap
    if main_table is not None and len(main_table) > 0:
        data = main_table.copy()
        welfare_col = "welfare_hat"
        budget_col = "budget_hat"
        welfare_ci = None
    elif bootstrap is not None and len(bootstrap) > 0:
        data = bootstrap.copy()
        welfare_col = "welfare_mean"
        budget_col = "budget_mean"
        welfare_ci = True
    else:
        print("No welfare/budget data found.")
        return

    rules_order = ["status_quo_138", "sample_analog", "modified_sample_analog", "tradeoff"]
    rules_present = [r for r in rules_order if r in data["rule"].values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Welfare comparison
    welfare_vals = []
    welfare_errs_lo = []
    welfare_errs_hi = []
    labels = []
    colors = []

    for rule in rules_present:
        row = data[data["rule"] == rule].iloc[0]
        w = row[welfare_col]
        welfare_vals.append(w)
        labels.append(RULE_LABELS.get(rule, rule))
        colors.append(RULE_COLORS.get(rule, "#333333"))

        if welfare_ci and "welfare_ci_lower" in row and "welfare_ci_upper" in row:
            welfare_errs_lo.append(w - row["welfare_ci_lower"])
            welfare_errs_hi.append(row["welfare_ci_upper"] - w)
        else:
            welfare_errs_lo.append(0)
            welfare_errs_hi.append(0)

    x = np.arange(len(labels))
    bars = ax1.bar(x, welfare_vals, color=colors, alpha=0.85, width=0.6)
    for i, (bar, elo, ehi) in enumerate(zip(bars, welfare_errs_lo, welfare_errs_hi)):
        if elo > 0 or ehi > 0:
            ax1.errorbar(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                         yerr=[[elo], [ehi]], fmt="none", color="black", capsize=4, linewidth=1)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("Estimated Welfare")
    ax1.set_title("Welfare Comparison")

    # Budget comparison
    budget_vals = []
    budget_errs_lo = []
    budget_errs_hi = []

    for rule in rules_present:
        row = data[data["rule"] == rule].iloc[0]
        b = row[budget_col]
        budget_vals.append(b)

        if welfare_ci and "budget_ci_lower" in row and "budget_ci_upper" in row:
            budget_errs_lo.append(b - row["budget_ci_lower"])
            budget_errs_hi.append(row["budget_ci_upper"] - b)
        else:
            budget_errs_lo.append(0)
            budget_errs_hi.append(0)

    bars2 = ax2.bar(x, budget_vals, color=colors, alpha=0.85, width=0.6)
    for i, (bar, elo, ehi) in enumerate(zip(bars2, budget_errs_lo, budget_errs_hi)):
        if elo > 0 or ehi > 0:
            ax2.errorbar(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                         yerr=[[elo], [ehi]], fmt="none", color="black", capsize=4, linewidth=1)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylabel("Estimated Budget ($)")
    ax2.set_title("Budget Comparison")

    fig.suptitle("Paper 3: Welfare and Budget Comparison (OHIE)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "welfare_budget_comparison.png")
    fig.savefig(output_dir / "welfare_budget_comparison.pdf")
    plt.close(fig)
    print(f"Saved welfare/budget comparison to {output_dir}/welfare_budget_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 visualization")
    parser.add_argument("--run-dir", type=str, required=True,
                        help="Paper 3 run directory (e.g., runs/paper3_ohie_ewm)")
    parser.add_argument("--output-dir", type=str, default="figures/paper3",
                        help="Output directory for figures")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)

    plot_policy_thresholds(run_dir, output_dir)
    plot_welfare_budget_comparison(run_dir, output_dir)

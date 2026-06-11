"""Shared matplotlib style and I/O helpers for visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ── Color palette (colorblind-friendly) ──
METHOD_COLORS: dict[str, str] = {
    "ignore_cost": "#888888",
    "direct_ratio": "#E69F00",
    "linear_parametric": "#56B4E9",
    "instrumental_forest": "#009E73",
    "direct_roi_paper2": "#CC79A7",
}

METHOD_LABELS: dict[str, str] = {
    "ignore_cost": "Ignore Cost",
    "direct_ratio": "Direct Ratio",
    "linear_parametric": "Linear Parametric",
    "instrumental_forest": "Instrumental Forest",
    "direct_roi_paper2": "DRP",
}

RULE_COLORS: dict[str, str] = {
    "sample_analog": "#E69F00",
    "modified_sample_analog": "#56B4E9",
    "tradeoff": "#009E73",
    "status_quo_138": "#888888",
}

RULE_LABELS: dict[str, str] = {
    "sample_analog": "Sample Analog",
    "modified_sample_analog": "Modified Sample Analog",
    "tradeoff": "Trade-off Rule",
    "status_quo_138": "Status Quo (138% FPL)",
}


def apply_paper_style() -> None:
    """Apply a clean academic style to matplotlib."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_curves(run_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load all *_curve.csv files from a run directory.

    Returns a dict mapping method name to curve DataFrame.
    """
    run_dir = Path(run_dir)
    curves: dict[str, pd.DataFrame] = {}
    for f in sorted(run_dir.glob("*_curve.csv")):
        method_name = f.stem.replace("_curve", "")
        curves[method_name] = pd.read_csv(f)
    return curves


def load_metrics(run_dir: str | Path) -> pd.DataFrame:
    """Load metrics.csv from a run directory."""
    return pd.read_csv(Path(run_dir) / "metrics.csv")


def load_bootstrap_metrics(run_dir: str | Path) -> pd.DataFrame | None:
    """Load bootstrap_metrics.csv if it exists."""
    p = Path(run_dir) / "bootstrap_metrics.csv"
    if p.exists():
        return pd.read_csv(p)
    return None

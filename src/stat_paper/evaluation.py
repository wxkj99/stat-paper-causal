from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class EvaluationResult:
    scores: pd.DataFrame
    curve: pd.DataFrame
    metrics: pd.DataFrame
    summary: dict[str, float]


def evaluate_scores(
    scores: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray,
    propensity: np.ndarray,
    budgets: list[float],
    mode: str = "ipw",
    nuisance: dict[str, np.ndarray] | None = None,
) -> EvaluationResult:
    if scores.ndim != 1:
        raise ValueError("Scores must be a 1D array.")
    if propensity.ndim != 1 or len(propensity) != len(scores):
        raise ValueError("Propensity must be a 1D array with the same length as scores.")
    if mode not in {"ipw", "dr"}:
        raise ValueError(f"Unsupported evaluation mode: {mode}")

    pseudo_y, pseudo_c = _build_pseudo_outcomes(
        mode=mode,
        W=W,
        Y=Y,
        C=C,
        propensity=propensity,
        nuisance=nuisance,
    )

    tau_y_hat = float(np.mean(pseudo_y))
    tau_c_hat = float(np.mean(pseudo_c))
    curve = qini_value_curve(
        scores=scores,
        pseudo_y=pseudo_y,
        pseudo_c=pseudo_c,
        tau_y_hat=tau_y_hat,
        tau_c_hat=tau_c_hat,
    )
    cumulative_gain = curve["cumulative_gain"].to_numpy()
    cumulative_cost = curve["cumulative_cost"].to_numpy()
    budget_selection_cost = curve["budget_selection_cost"].to_numpy()
    treat_fraction = curve["treat_fraction"].to_numpy()

    metrics_rows = []
    for budget in budgets:
        feasible = np.flatnonzero(budget_selection_cost <= budget)
        if len(feasible) == 0:
            idx = 0
            spent = 0.0
            selection_cost = 0.0
            treated = 0.0
            q_value = 0.0
        else:
            idx = int(feasible[-1])
            spent = float(cumulative_cost[idx])
            selection_cost = float(budget_selection_cost[idx])
            treated = float(treat_fraction[idx])
            q_value = float(cumulative_gain[idx])
        uniform_value = float(_safe_uniform_value(np.array([budget]), tau_y_hat, tau_c_hat)[0])
        lift = q_value - uniform_value
        metrics_rows.append(
            {
                "budget": float(budget),
                "q_value": q_value,
                "uniform_value": uniform_value,
                "lift": lift,
                "spent_cost": spent,
                "budget_selection_cost": selection_cost,
                "treat_fraction": treated,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    qini_coefficient = _estimate_qini(curve)
    aucc_value = zhou_aucc(
        scores=scores,
        W=W,
        Y=Y,
        C=C,
        propensity=propensity,
        mode=mode,
        nuisance=nuisance,
    )
    metrics_df["tau_y_hat"] = tau_y_hat
    metrics_df["tau_c_hat"] = tau_c_hat
    metrics_df["qini_coefficient"] = qini_coefficient
    metrics_df["aucc"] = aucc_value
    metrics_df["evaluation_mode"] = mode
    metrics_df["evaluation_definition"] = f"{mode}_qini_pseudo_outcome__zhou_aucc_weighted"

    scores_df = pd.DataFrame(
        {
            "score": scores,
            "propensity": propensity,
            "pseudo_gain": pseudo_y,
            "pseudo_cost": pseudo_c,
        }
    )
    summary = {
        "tau_y_hat": tau_y_hat,
        "tau_c_hat": tau_c_hat,
        "qini_coefficient": qini_coefficient,
        "aucc": aucc_value,
    }
    return EvaluationResult(scores=scores_df, curve=curve, metrics=metrics_df, summary=summary)


def qini_value_curve(
    *,
    scores: np.ndarray,
    pseudo_y: np.ndarray,
    pseudo_c: np.ndarray,
    tau_y_hat: float,
    tau_c_hat: float,
) -> pd.DataFrame:
    """Fixed-priority value curve used for Paper 1 QINI/lift evaluation."""
    order = np.argsort(-scores, kind="mergesort")
    n_obs = len(scores)
    cumulative_gain = np.cumsum(pseudo_y[order]) / n_obs
    cumulative_cost = np.cumsum(pseudo_c[order]) / n_obs
    budget_selection_cost = np.maximum.accumulate(np.maximum(cumulative_cost, 0.0))
    treat_fraction = np.arange(1, n_obs + 1) / n_obs
    curve = pd.DataFrame(
        {
            "rank": np.arange(1, n_obs + 1),
            "treat_fraction": treat_fraction,
            "score": scores[order],
            "q_value": cumulative_gain,
            "cumulative_gain": cumulative_gain,
            "cumulative_cost": cumulative_cost,
            "budget_selection_cost": budget_selection_cost,
        }
    )
    curve["uniform_value"] = _safe_uniform_value(curve["cumulative_cost"].to_numpy(), tau_y_hat, tau_c_hat)
    curve["lift"] = curve["q_value"] - curve["uniform_value"]
    return curve


def bootstrap_evaluation(
    scores: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray,
    propensity: np.ndarray,
    budgets: list[float],
    mode: str = "ipw",
    nuisance: dict[str, np.ndarray] | None = None,
    *,
    cluster: np.ndarray | None = None,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index_groups = _build_bootstrap_groups(cluster, len(scores))
    rows: list[dict[str, float]] = []
    for _ in range(int(n_bootstrap)):
        sampled_groups = rng.integers(0, len(index_groups), size=len(index_groups))
        indices = np.concatenate([index_groups[idx] for idx in sampled_groups])
        nuisance_subset = None
        if nuisance is not None:
            nuisance_subset = {key: values[indices] for key, values in nuisance.items()}
        result = evaluate_scores(
            scores=scores[indices],
            W=W[indices],
            Y=Y[indices],
            C=C[indices],
            propensity=propensity[indices],
            budgets=budgets,
            mode=mode,
            nuisance=nuisance_subset,
        )
        metrics = result.metrics.loc[:, ["budget", "q_value", "lift"]].copy()
        metrics["qini_coefficient"] = float(result.summary["qini_coefficient"])
        metrics["aucc"] = float(result.summary["aucc"])
        rows.append(metrics)
    bootstrap_df = pd.concat(rows, ignore_index=True)
    quantiles = (
        bootstrap_df.groupby("budget", sort=True)
        .agg(
            q_value_mean=("q_value", "mean"),
            q_value_ci_lower=("q_value", lambda s: float(np.quantile(s, alpha / 2))),
            q_value_ci_upper=("q_value", lambda s: float(np.quantile(s, 1 - alpha / 2))),
            lift_mean=("lift", "mean"),
            lift_ci_lower=("lift", lambda s: float(np.quantile(s, alpha / 2))),
            lift_ci_upper=("lift", lambda s: float(np.quantile(s, 1 - alpha / 2))),
            qini_mean=("qini_coefficient", "mean"),
            qini_ci_lower=("qini_coefficient", lambda s: float(np.quantile(s, alpha / 2))),
            qini_ci_upper=("qini_coefficient", lambda s: float(np.quantile(s, 1 - alpha / 2))),
            aucc_mean=("aucc", "mean"),
            aucc_ci_lower=("aucc", lambda s: float(np.quantile(s, alpha / 2))),
            aucc_ci_upper=("aucc", lambda s: float(np.quantile(s, 1 - alpha / 2))),
        )
        .reset_index()
    )
    return quantiles


def _build_pseudo_outcomes(
    mode: str,
    W: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray,
    propensity: np.ndarray,
    nuisance: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "ipw":
        return (
            (W / propensity - (1 - W) / (1 - propensity)) * Y,
            (W / propensity - (1 - W) / (1 - propensity)) * C,
        )
    if nuisance is None:
        raise ValueError("DR evaluation requires nuisance predictions.")
    required = {"mu1_y", "mu0_y", "mu1_c", "mu0_c"}
    missing = sorted(required.difference(nuisance))
    if missing:
        raise ValueError(f"Missing nuisance predictions for DR evaluation: {missing}")
    mu1_y = nuisance["mu1_y"]
    mu0_y = nuisance["mu0_y"]
    mu1_c = nuisance["mu1_c"]
    mu0_c = nuisance["mu0_c"]
    pseudo_y = mu1_y - mu0_y + W / propensity * (Y - mu1_y) - (1 - W) / (1 - propensity) * (Y - mu0_y)
    pseudo_c = mu1_c - mu0_c + W / propensity * (C - mu1_c) - (1 - W) / (1 - propensity) * (C - mu0_c)
    return pseudo_y, pseudo_c


def _safe_uniform_value(budgets: np.ndarray, tau_y_hat: float, tau_c_hat: float) -> np.ndarray:
    if abs(tau_c_hat) < 1e-12:
        return np.zeros_like(budgets, dtype=float)
    return budgets * tau_y_hat / tau_c_hat


def zhou_aucc(
    scores: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray,
    propensity: np.ndarray,
    mode: str = "ipw",
    nuisance: dict[str, np.ndarray] | None = None,
) -> float:
    """Compute AUCC (Area Under Cost Curve) for binary treatment.

    Follows the binary-treatment specialisation of MT-AUCC (Zhou et al., AAAI 2023):
    sort by descending score, compute incremental reward/cost curves from prefix
    treated-control weighted means, then normalise by the random curve.
    """
    n = len(scores)
    order = np.argsort(-scores, kind="mergesort")
    W_sorted = W[order]
    p_sorted = propensity[order]
    k = np.arange(1, n + 1, dtype=np.float64)

    if mode == "ipw":
        treatment_weight = W_sorted / p_sorted
        control_weight = (1 - W_sorted) / (1 - p_sorted)
        cum_t_y = np.cumsum(treatment_weight * Y[order])
        cum_t_c = np.cumsum(treatment_weight * C[order])
        cum_c_y = np.cumsum(control_weight * Y[order])
        cum_c_c = np.cumsum(control_weight * C[order])
        denom_t = np.cumsum(treatment_weight)
        denom_c = np.cumsum(control_weight)
        valid = (denom_t > 0) & (denom_c > 0)
        if not valid.any():
            return float("nan")
        mean_t_y = np.divide(cum_t_y, denom_t, out=np.zeros_like(cum_t_y), where=denom_t > 0)
        mean_c_y = np.divide(cum_c_y, denom_c, out=np.zeros_like(cum_c_y), where=denom_c > 0)
        mean_t_c = np.divide(cum_t_c, denom_t, out=np.zeros_like(cum_t_c), where=denom_t > 0)
        mean_c_c = np.divide(cum_c_c, denom_c, out=np.zeros_like(cum_c_c), where=denom_c > 0)
        delta_r = (mean_t_y - mean_c_y) * k / n
        delta_c = (mean_t_c - mean_c_c) * k / n
    else:
        if nuisance is None:
            raise ValueError("DR evaluation requires nuisance predictions for AUCC.")
        mu1_y = nuisance["mu1_y"][order]
        mu0_y = nuisance["mu0_y"][order]
        mu1_c = nuisance["mu1_c"][order]
        mu0_c = nuisance["mu0_c"][order]
        aug_t_y = mu1_y + W_sorted / p_sorted * (Y[order] - mu1_y)
        aug_t_c = mu1_c + W_sorted / p_sorted * (C[order] - mu1_c)
        aug_c_y = mu0_y + (1 - W_sorted) / (1 - p_sorted) * (Y[order] - mu0_y)
        aug_c_c = mu0_c + (1 - W_sorted) / (1 - p_sorted) * (C[order] - mu0_c)
        delta_r = np.cumsum(aug_t_y - aug_c_y) / n
        delta_c = np.cumsum(aug_t_c - aug_c_c) / n
        valid = np.ones(n, dtype=bool)

    delta_r_valid = delta_r[valid]
    delta_c_valid = delta_c[valid]

    am = _trapezoid(delta_r_valid, delta_c_valid)

    total_delta_r = float(delta_r_valid[-1])
    total_delta_c = float(delta_c_valid[-1])
    ar = 0.5 * abs(total_delta_c) * abs(total_delta_r)
    if ar < 1e-15:
        return float("nan")
    return am / (2.0 * ar)


def _estimate_qini(curve: pd.DataFrame) -> float:
    points = pd.concat(
        [
            pd.DataFrame([{"cumulative_cost": 0.0, "lift": 0.0}]),
            curve.loc[:, ["cumulative_cost", "lift"]],
        ],
        ignore_index=True,
    ).sort_values("cumulative_cost", kind="mergesort")
    return _trapezoid(points["lift"].to_numpy(), points["cumulative_cost"].to_numpy())


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(y, x))
    return float(np.trapz(y, x))


def _build_bootstrap_groups(cluster: np.ndarray | None, n_obs: int) -> list[np.ndarray]:
    if cluster is None:
        return [np.array([idx], dtype=int) for idx in range(n_obs)]
    groups: list[np.ndarray] = []
    cluster = np.asarray(cluster)
    for value in pd.unique(cluster):
        groups.append(np.flatnonzero(cluster == value))
    if not groups:
        raise ValueError("Bootstrap grouping requires at least one observation.")
    return groups

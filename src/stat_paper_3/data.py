from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stat_paper_3.config import Paper3DataConfig


@dataclass(slots=True)
class Paper3Dataset:
    data: pd.DataFrame
    propensity: np.ndarray
    benefit_hat: np.ndarray
    cost_hat: np.ndarray
    cost_main_observed: np.ndarray
    cost_alt_observed: np.ndarray | None
    child_group: np.ndarray


def load_paper3_dataset(config: Paper3DataConfig, *, children_cap: int) -> Paper3Dataset:
    df = pd.read_csv(config.path).copy()
    df = df.loc[df[config.sample_filter_col].astype(bool)].copy()
    df = apply_sample_mode(df=df, config=config)
    return build_paper3_dataset_from_frame(df=df, config=config, children_cap=children_cap)


def apply_sample_mode(*, df: pd.DataFrame, config: Paper3DataConfig) -> pd.DataFrame:
    df = df.copy()
    mode = config.sample_mode.lower()
    if mode == "base":
        return df
    if mode != "strict":
        raise ValueError(f"Unsupported sample_mode: {config.sample_mode}")

    required = [
        config.income_col,
        config.enrollment_col,
        config.outcome_col,
    ]
    if config.strict_children_source_col:
        required.append(config.strict_children_source_col)
    mask = pd.Series(True, index=df.index)
    for col in required:
        if col in df.columns:
            mask &= df[col].notna()
    return df.loc[mask].copy()


def build_paper3_dataset_from_frame(
    *,
    df: pd.DataFrame,
    config: Paper3DataConfig,
    children_cap: int,
) -> Paper3Dataset:
    df = df.copy()
    df["children_group"] = _sanitize_children(df[config.children_col], children_cap=children_cap)
    _ensure_cost_column(df=df, config=config, cost_col=config.cost_col_main, label="main")
    df["paper3_cost_main"] = df[config.cost_col_main].to_numpy(dtype=float)
    if config.alt_cost_col:
        _ensure_cost_column(df=df, config=config, cost_col=config.alt_cost_col, label="alt", required=False)
    if config.alt_cost_col and config.alt_cost_col in df.columns:
        df["paper3_cost_alt"] = df[config.alt_cost_col].to_numpy(dtype=float)
        cost_alt_observed: np.ndarray | None = df["paper3_cost_alt"].to_numpy(dtype=float)
    else:
        cost_alt_observed = None

    if config.propensity.mode == "estimated":
        if not config.propensity.feature_cols:
            raise ValueError("Estimated propensity mode requires feature_cols.")
        propensity = _estimate_saturated_propensity(
            df=df,
            treatment_col=config.treatment_col,
            feature_cols=config.propensity.feature_cols,
        )
    elif config.propensity.mode == "constant":
        treatment_prob = float(df[config.treatment_col].mean())
        propensity = np.full(len(df), treatment_prob, dtype=float)
    else:
        raise ValueError(f"Unsupported propensity mode: {config.propensity.mode}")

    benefit_hat = _estimate_aipw_signal(
        df=df,
        treatment_col=config.treatment_col,
        outcome_col=config.outcome_col,
        propensity=propensity,
        feature_cols=config.propensity.feature_cols,
    )
    cost_hat = _estimate_aipw_potential_outcome(
        df=df,
        treatment_col=config.treatment_col,
        outcome_col="paper3_cost_main",
        propensity=propensity,
        feature_cols=config.propensity.feature_cols,
    )

    return Paper3Dataset(
        data=df,
        propensity=propensity,
        benefit_hat=benefit_hat,
        cost_hat=cost_hat,
        cost_main_observed=df["paper3_cost_main"].to_numpy(dtype=float),
        cost_alt_observed=cost_alt_observed,
        child_group=df["children_group"].to_numpy(dtype=int),
    )


def _ensure_cost_column(
    *,
    df: pd.DataFrame,
    config: Paper3DataConfig,
    cost_col: str,
    label: str,
    required: bool = True,
) -> None:
    if cost_col in df.columns:
        return
    if cost_col == "C_per_enrollee_3300":
        df[cost_col] = df[config.enrollment_col].to_numpy(dtype=float) * float(config.cost_per_enrollee)
        return
    if required:
        raise ValueError(f"Missing {label} cost column: {cost_col}")


def _sanitize_children(values: pd.Series, *, children_cap: int) -> np.ndarray:
    children = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    children = np.clip(children, 0.0, float(children_cap))
    return np.rint(children).astype(int)


def _estimate_saturated_propensity(
    df: pd.DataFrame,
    treatment_col: str,
    feature_cols: list[str],
) -> np.ndarray:
    work = df.loc[:, feature_cols].copy()
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(work[col]):
            work[col] = work[col].fillna(float(work[col].median()))
        else:
            work[col] = work[col].fillna("__missing__").astype(str)
    key = pd.MultiIndex.from_frame(work, names=feature_cols)
    treatment = df[treatment_col].to_numpy(dtype=float)
    propensity_by_cell = pd.Series(treatment, index=key).groupby(level=list(range(len(feature_cols)))).mean()
    propensity = propensity_by_cell.loc[key].to_numpy(dtype=float)
    return np.clip(propensity, 1e-3, 1 - 1e-3)


def _estimate_aipw_potential_outcome(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    propensity: np.ndarray,
    feature_cols: list[str],
) -> np.ndarray:
    """AIPW estimator for E[Z(1)], the potential outcome under treatment.

    Follows Sun (2026, Section 4.3.1):
        C*_i = gamma_Z(V_i, 1) + (D_i / p(V_i)) * (Z_i - gamma_Z(V_i, D_i))

    Unlike the treatment-effect AIPW, this does NOT subtract mu0 or include
    a control-group correction, because the budget function B(g; P) = E[C* g(X)]
    measures expected spending under treatment for the eligible population.
    """
    work = df.loc[:, feature_cols].copy()
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(work[col]):
            work[col] = work[col].fillna(float(work[col].median()))
        else:
            work[col] = work[col].fillna("__missing__").astype(str)
    key = pd.MultiIndex.from_frame(work, names=feature_cols)

    treatment = df[treatment_col].to_numpy(dtype=int)
    outcome = df[outcome_col].to_numpy(dtype=float)
    group = pd.DataFrame({"outcome": outcome, "treatment": treatment}, index=key)
    mu1 = group.loc[group["treatment"] == 1, "outcome"].groupby(level=list(range(len(feature_cols)))).mean()
    mu0 = group.loc[group["treatment"] == 0, "outcome"].groupby(level=list(range(len(feature_cols)))).mean()
    mu1_values = mu1.reindex(key).fillna(float(np.mean(outcome[treatment == 1]))).to_numpy(dtype=float)
    mu0_values = mu0.reindex(key).fillna(float(np.mean(outcome[treatment == 0]))).to_numpy(dtype=float)
    mu_d = np.where(treatment == 1, mu1_values, mu0_values)
    score = mu1_values + (treatment / propensity) * (outcome - mu_d)
    return score.astype(float)


def _estimate_aipw_signal(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    propensity: np.ndarray,
    feature_cols: list[str],
) -> np.ndarray:
    work = df.loc[:, feature_cols].copy()
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(work[col]):
            work[col] = work[col].fillna(float(work[col].median()))
        else:
            work[col] = work[col].fillna("__missing__").astype(str)
    key = pd.MultiIndex.from_frame(work, names=feature_cols)

    treatment = df[treatment_col].to_numpy(dtype=int)
    outcome = df[outcome_col].to_numpy(dtype=float)
    group = pd.DataFrame({"outcome": outcome, "treatment": treatment}, index=key)
    mu1 = group.loc[group["treatment"] == 1, "outcome"].groupby(level=list(range(len(feature_cols)))).mean()
    mu0 = group.loc[group["treatment"] == 0, "outcome"].groupby(level=list(range(len(feature_cols)))).mean()
    mu1_values = mu1.reindex(key).fillna(float(np.mean(outcome[treatment == 1]))).to_numpy(dtype=float)
    mu0_values = mu0.reindex(key).fillna(float(np.mean(outcome[treatment == 0]))).to_numpy(dtype=float)
    mu_w = np.where(treatment == 1, mu1_values, mu0_values)
    score = (
        mu1_values
        - mu0_values
        + (treatment / propensity - (1 - treatment) / (1 - propensity)) * (outcome - mu_w)
    )
    return score.astype(float)

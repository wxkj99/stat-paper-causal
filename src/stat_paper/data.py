from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from stat_paper.config import DataConfig


@dataclass(slots=True)
class DatasetSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    X_train: np.ndarray
    X_test: np.ndarray
    W_train: np.ndarray
    W_test: np.ndarray
    Y_train: np.ndarray
    Y_test: np.ndarray
    C_train: np.ndarray
    C_test: np.ndarray
    p_train: np.ndarray
    p_test: np.ndarray
    cluster_train: np.ndarray | None
    cluster_test: np.ndarray | None


OHIE_COLUMN_ALIASES = {
    "edu": "edu_0m",
    "income_pctfpl": "hhinc_pctfpl",
    "dx_dep": "dep_dx_0m",
}


def load_dataset(config: DataConfig, seed: int) -> DatasetSplit:
    if config.dataset_type == "criteo":
        return _load_criteo_dataset(config)
    if config.dataset_type == "ohie":
        return _load_ohie_dataset(config, seed=seed)
    raise ValueError(f"Unsupported dataset_type: {config.dataset_type}")


def _load_criteo_dataset(config: DataConfig) -> DatasetSplit:
    df = pd.read_csv(config.path)
    train = df.loc[df[config.split_col] == config.train_value].copy()
    test = df.loc[df[config.split_col] == config.test_value].copy()
    return _build_split(config=config, train=train, test=test, p_train=None, p_test=None)


def _load_ohie_dataset(config: DataConfig, seed: int) -> DatasetSplit:
    df = pd.read_csv(config.path)
    df = _apply_ohie_column_aliases(df)
    if config.sample_filter_col:
        mask = df[config.sample_filter_col].astype(bool)
        df = df.loc[mask].copy()
    train = df.loc[df[config.split_col] == config.train_value].copy()
    test = df.loc[df[config.split_col] == config.test_value].copy()
    if config.propensity.mode == "estimated":
        if not config.propensity.feature_cols:
            raise ValueError("Estimated propensity requires feature_cols.")
        p_train, p_test = _estimate_propensity(
            train=train,
            test=test,
            treatment_col=config.treatment_col,
            feature_cols=config.propensity.feature_cols,
            seed=seed,
        )
    elif config.propensity.mode == "constant":
        p_train = None
        p_test = None
    else:
        raise ValueError(f"Unsupported propensity mode: {config.propensity.mode}")
    return _build_split(config=config, train=train, test=test, p_train=p_train, p_test=p_test)


def _build_split(
    config: DataConfig,
    train: pd.DataFrame,
    test: pd.DataFrame,
    p_train: np.ndarray | None,
    p_test: np.ndarray | None,
) -> DatasetSplit:
    if train.empty or test.empty:
        raise ValueError("Train/test split is empty. Check split_col and split values.")

    # Use train-based medians so the same config is reproducible across machines.
    cols_to_impute = list(config.all_feature_cols)
    for col in config.propensity.feature_cols:
        if col not in cols_to_impute:
            cols_to_impute.append(col)
    train, test = _impute_numeric_columns(train=train, test=test, columns=cols_to_impute)

    X_train = train[config.feature_cols].to_numpy(dtype=float)
    X_test = test[config.feature_cols].to_numpy(dtype=float)
    W_train = train[config.treatment_col].to_numpy(dtype=int)
    W_test = test[config.treatment_col].to_numpy(dtype=int)
    Y_train = train[config.outcome_col].to_numpy(dtype=float)
    Y_test = test[config.outcome_col].to_numpy(dtype=float)
    C_train = train[config.cost_col].to_numpy(dtype=float)
    C_test = test[config.cost_col].to_numpy(dtype=float)
    if p_train is None:
        treatment_prob = float(W_train.mean())
        if not 0.0 < treatment_prob < 1.0:
            raise ValueError("Treatment probability must be strictly between 0 and 1.")
        p_train = np.full(len(train), treatment_prob, dtype=float)
        p_test = np.full(len(test), treatment_prob, dtype=float)
    cluster_train = train["household_id"].to_numpy() if "household_id" in train.columns else None
    cluster_test = test["household_id"].to_numpy() if "household_id" in test.columns else None

    return DatasetSplit(
        train=train,
        test=test,
        X_train=X_train,
        X_test=X_test,
        W_train=W_train,
        W_test=W_test,
        Y_train=Y_train,
        Y_test=Y_test,
        C_train=C_train,
        C_test=C_test,
        p_train=p_train,
        p_test=p_test,
        cluster_train=cluster_train,
        cluster_test=cluster_test,
    )


def _impute_numeric_columns(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()
    for col in columns:
        if col not in train.columns:
            continue
        fill_value = float(train[col].median())
        train[col] = train[col].fillna(fill_value)
        test[col] = test[col].fillna(fill_value)
    return train, test


def _apply_ohie_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for target, source in OHIE_COLUMN_ALIASES.items():
        if target not in df.columns and source in df.columns:
            df[target] = df[source]
    return df


def _estimate_propensity(
    train: pd.DataFrame,
    test: pd.DataFrame,
    treatment_col: str,
    feature_cols: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    model = LogisticRegression(
        random_state=seed,
        max_iter=1000,
        solver="lbfgs",
    )
    X_train = train[feature_cols].to_numpy(dtype=float)
    X_test = test[feature_cols].to_numpy(dtype=float)
    W_train = train[treatment_col].to_numpy(dtype=int)
    model.fit(X_train, W_train)
    p_train = model.predict_proba(X_train)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    p_train = np.clip(p_train, 1e-3, 1 - 1e-3)
    p_test = np.clip(p_test, 1e-3, 1 - 1e-3)
    return p_train, p_test

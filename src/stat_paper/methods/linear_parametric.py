from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold

from stat_paper.methods.base import ScoreMethod


@dataclass(slots=True)
class LinearParametricMethod(ScoreMethod):
    cross_fit_folds: int
    ridge: float
    add_intercept: bool
    outcome_forest_params: dict
    cost_forest_params: dict
    propensity_forest_params: dict
    seed: int
    feature_names: list[str] | None = None
    name: str = "linear_parametric"
    _beta: np.ndarray | None = None
    _beta_table: pd.DataFrame | None = None
    _hy_model: RandomForestRegressor | None = None
    _hc_model: RandomForestRegressor | None = None
    _hw_model: RandomForestClassifier | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        X_design = self._prepare_design(X)
        y_tilde, c_tilde, w_tilde = self._cross_fit_residuals(X, W, Y, C)
        D = c_tilde[:, None] * X_design
        Z = w_tilde[:, None] * X_design
        self._beta = self._solve_iv(Z=Z, D=D, y=y_tilde)
        self._beta_table = self._build_beta_table(Z=Z, D=D, y=y_tilde)
        self._fit_full_sample_models(X=X, W=W, Y=Y, C=C)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        beta = self._require_beta()
        X_design = self._prepare_design(X)
        return X_design @ beta

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        hy_model = self._require_hy_model()
        hc_model = self._require_hc_model()
        hw_model = self._require_hw_model()
        return {
            "score_linear": self.predict_score(X),
            "h_y_hat": hy_model.predict(X).reshape(-1),
            "h_c_hat": hc_model.predict(X).reshape(-1),
            "h_w_hat": self._clip_propensity(hw_model.predict_proba(X)[:, 1]),
        }

    def get_artifacts(self) -> dict[str, pd.DataFrame | dict[str, float | int | str]]:
        beta_table = self._require_beta_table().copy()
        summary = {
            "cross_fit_folds": int(self.cross_fit_folds),
            "ridge": float(self.ridge),
            "add_intercept": bool(self.add_intercept),
        }
        return {"beta_table": beta_table, "summary": summary}

    def _cross_fit_residuals(
        self,
        X: np.ndarray,
        W: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_obs = X.shape[0]
        hy_hat = np.zeros(n_obs, dtype=float)
        hc_hat = np.zeros(n_obs, dtype=float)
        hw_hat = np.zeros(n_obs, dtype=float)
        splitter = self._build_splitter(W)

        for train_idx, valid_idx in splitter.split(X, W):
            hy_model = self._build_outcome_model(self.outcome_forest_params)
            hc_model = self._build_outcome_model(self.cost_forest_params)
            hw_model = self._build_propensity_model()
            hy_model.fit(X[train_idx], Y[train_idx])
            hc_model.fit(X[train_idx], C[train_idx])
            hw_model.fit(X[train_idx], W[train_idx])
            hy_hat[valid_idx] = hy_model.predict(X[valid_idx]).reshape(-1)
            hc_hat[valid_idx] = hc_model.predict(X[valid_idx]).reshape(-1)
            hw_hat[valid_idx] = hw_model.predict_proba(X[valid_idx])[:, 1]

        hw_hat = self._clip_propensity(hw_hat)
        return Y - hy_hat, C - hc_hat, W - hw_hat

    def _build_splitter(self, W: np.ndarray) -> StratifiedKFold:
        treated = int(np.sum(W == 1))
        control = int(np.sum(W == 0))
        n_splits = min(int(self.cross_fit_folds), treated, control)
        if n_splits < 2:
            raise ValueError("Linear parametric method requires at least two samples in each treatment arm.")
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)

    def _solve_iv(self, Z: np.ndarray, D: np.ndarray, y: np.ndarray) -> np.ndarray:
        lhs = Z.T @ D
        rhs = Z.T @ y
        ridge_matrix = self.ridge * np.eye(lhs.shape[0], dtype=float)
        return np.linalg.solve(lhs + ridge_matrix, rhs)

    def _build_beta_table(self, Z: np.ndarray, D: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        beta = self._require_beta()
        u_hat = y - D @ beta
        n_obs = D.shape[0]
        A = (Z.T @ D) / n_obs
        meat = np.zeros((Z.shape[1], Z.shape[1]), dtype=float)
        for idx in range(n_obs):
            zi = Z[idx]
            meat += np.outer(zi, zi) * (u_hat[idx] ** 2)
        B = meat / n_obs
        ridge_matrix = self.ridge * np.eye(A.shape[0], dtype=float)
        A_inv = np.linalg.inv(A + ridge_matrix)
        vcov = (A_inv @ B @ A_inv.T) / n_obs
        se = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
        ci_half = 1.96 * se
        names = self._feature_names(beta.shape[0])
        return pd.DataFrame(
            {
                "feature": names,
                "beta": beta,
                "robust_se": se,
                "t_stat": np.divide(beta, se, out=np.zeros_like(beta), where=se > 0),
                "ci_lower": beta - ci_half,
                "ci_upper": beta + ci_half,
            }
        )

    def _fit_full_sample_models(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        self._hy_model = self._build_outcome_model(self.outcome_forest_params)
        self._hc_model = self._build_outcome_model(self.cost_forest_params)
        self._hw_model = self._build_propensity_model()
        self._hy_model.fit(X, Y)
        self._hc_model.fit(X, C)
        self._hw_model.fit(X, W)

    def _prepare_design(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if not self.add_intercept:
            return X
        intercept = np.ones((X.shape[0], 1), dtype=float)
        return np.hstack([intercept, X])

    def _feature_names(self, n_features: int) -> list[str]:
        if self.add_intercept:
            base = ["intercept"]
            if self.feature_names is None:
                base.extend([f"x{i}" for i in range(n_features - 1)])
            else:
                base.extend(self.feature_names)
            return base
        if self.feature_names is None:
            return [f"x{i}" for i in range(n_features)]
        return list(self.feature_names)

    def _build_outcome_model(self, params: dict) -> RandomForestRegressor:
        max_depth = params.get("max_depth", None)
        max_depth = None if max_depth in (None, "None") else int(max_depth)
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 300)),
            min_samples_leaf=int(params.get("min_samples_leaf", 10)),
            max_depth=max_depth,
            random_state=self.seed,
            n_jobs=-1,
        )

    def _build_propensity_model(self) -> RandomForestClassifier:
        params = dict(self.propensity_forest_params)
        max_depth = params.get("max_depth", None)
        max_depth = None if max_depth in (None, "None") else int(max_depth)
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            min_samples_leaf=int(params.get("min_samples_leaf", 10)),
            max_depth=max_depth,
            random_state=self.seed,
            n_jobs=-1,
        )

    def _clip_propensity(self, values: np.ndarray) -> np.ndarray:
        return np.clip(values, 1e-3, 1 - 1e-3)

    def _require_beta(self) -> np.ndarray:
        if self._beta is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._beta

    def _require_beta_table(self) -> pd.DataFrame:
        if self._beta_table is None:
            raise RuntimeError("Method must be fit before reading artifacts.")
        return self._beta_table

    def _require_hy_model(self) -> RandomForestRegressor:
        if self._hy_model is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._hy_model

    def _require_hc_model(self) -> RandomForestRegressor:
        if self._hc_model is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._hc_model

    def _require_hw_model(self) -> RandomForestClassifier:
        if self._hw_model is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._hw_model

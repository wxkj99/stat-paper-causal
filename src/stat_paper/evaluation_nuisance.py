from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor


@dataclass(slots=True)
class EvaluationNuisanceModel:
    outcome_forest_params: dict
    cost_forest_params: dict
    seed: int
    _mu1_y_model: RandomForestRegressor | None = None
    _mu0_y_model: RandomForestRegressor | None = None
    _mu1_c_model: RandomForestRegressor | None = None
    _mu0_c_model: RandomForestRegressor | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        treated_mask = W == 1
        control_mask = W == 0
        if treated_mask.sum() == 0 or control_mask.sum() == 0:
            raise ValueError("Both treatment arms are required to fit evaluation nuisance models.")

        self._mu1_y_model = self._build_regressor(self.outcome_forest_params)
        self._mu0_y_model = self._build_regressor(self.outcome_forest_params)
        self._mu1_c_model = self._build_regressor(self.cost_forest_params)
        self._mu0_c_model = self._build_regressor(self.cost_forest_params)
        self._mu1_y_model.fit(X[treated_mask], Y[treated_mask])
        self._mu0_y_model.fit(X[control_mask], Y[control_mask])
        self._mu1_c_model.fit(X[treated_mask], C[treated_mask])
        self._mu0_c_model.fit(X[control_mask], C[control_mask])

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "mu1_y": self._require_mu1_y_model().predict(X).reshape(-1),
            "mu0_y": self._require_mu0_y_model().predict(X).reshape(-1),
            "mu1_c": self._require_mu1_c_model().predict(X).reshape(-1),
            "mu0_c": self._require_mu0_c_model().predict(X).reshape(-1),
        }

    def _build_regressor(self, params: dict) -> RandomForestRegressor:
        max_depth = params.get("max_depth", None)
        max_depth = None if max_depth in (None, "None") else int(max_depth)
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            min_samples_leaf=int(params.get("min_samples_leaf", 10)),
            max_depth=max_depth,
            random_state=self.seed,
            n_jobs=-1,
        )

    def _require_mu1_y_model(self) -> RandomForestRegressor:
        if self._mu1_y_model is None:
            raise RuntimeError("Evaluation nuisance model must be fit before prediction.")
        return self._mu1_y_model

    def _require_mu0_y_model(self) -> RandomForestRegressor:
        if self._mu0_y_model is None:
            raise RuntimeError("Evaluation nuisance model must be fit before prediction.")
        return self._mu0_y_model

    def _require_mu1_c_model(self) -> RandomForestRegressor:
        if self._mu1_c_model is None:
            raise RuntimeError("Evaluation nuisance model must be fit before prediction.")
        return self._mu1_c_model

    def _require_mu0_c_model(self) -> RandomForestRegressor:
        if self._mu0_c_model is None:
            raise RuntimeError("Evaluation nuisance model must be fit before prediction.")
        return self._mu0_c_model

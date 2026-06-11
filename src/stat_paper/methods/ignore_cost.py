from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from stat_paper.methods.base import ScoreMethod


@dataclass(slots=True)
class IgnoreCostBaseline(ScoreMethod):
    causal_forest_params: dict
    seed: int
    name: str = "ignore_cost"
    _forest: CausalForestDML | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        cf_params = self._build_forest_params()
        self._forest = CausalForestDML(**cf_params)
        self._forest.fit(Y=Y, T=W, X=X)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["tau_y_hat"]

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        forest = self._require_forest()
        tau_y_hat = forest.effect(X).reshape(-1)
        return {"tau_y_hat": tau_y_hat}

    def _build_forest_params(self) -> dict:
        params = dict(self.causal_forest_params)
        n_estimators = int(params.get("n_estimators", 400))
        min_samples_leaf = int(params.get("min_samples_leaf", 10))
        max_depth = params.get("max_depth", None)
        max_depth = None if max_depth in (None, "None") else int(max_depth)
        max_samples = float(params.get("subsample_fr", 0.7))
        return {
            "model_y": RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=min_samples_leaf,
                random_state=self.seed,
                n_jobs=-1,
            ),
            "model_t": RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=min_samples_leaf,
                random_state=self.seed,
                n_jobs=-1,
            ),
            "n_estimators": n_estimators,
            "min_samples_leaf": min_samples_leaf,
            "max_depth": max_depth,
            "max_samples": max_samples,
            "discrete_treatment": True,
            "random_state": self.seed,
            "honest": True,
            "inference": False,
        }

    def _require_forest(self) -> CausalForestDML:
        if self._forest is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._forest

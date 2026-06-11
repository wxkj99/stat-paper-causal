from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from stat_paper.methods.base import ScoreMethod
from stat_paper.methods.ignore_cost import IgnoreCostBaseline


@dataclass(slots=True)
class DirectRatioBaseline(ScoreMethod):
    causal_forest_params: dict
    cost_forest_params: dict
    cost_mode: str
    eps: float
    seed: int
    name: str = "direct_ratio"
    _ignore_cost: IgnoreCostBaseline | None = None
    _cost_forest: RandomForestRegressor | None = None
    _cost_ignore_cost: IgnoreCostBaseline | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        self._ignore_cost = IgnoreCostBaseline(
            causal_forest_params=self.causal_forest_params,
            seed=self.seed,
        )
        self._ignore_cost.fit(X=X, W=W, Y=Y, C=C)

        if self.cost_mode == "zero_control":
            treated_mask = W == 1
            if treated_mask.sum() == 0:
                raise ValueError("Direct Ratio requires treated rows to fit the cost model.")
            self._cost_forest = self._build_cost_forest()
            # When C(0)=0, tau_C equals the treated-side conditional mean of observed cost.
            self._cost_forest.fit(X[treated_mask], C[treated_mask])
            self._cost_ignore_cost = None
            return

        if self.cost_mode == "causal_forest":
            self._cost_ignore_cost = IgnoreCostBaseline(
                causal_forest_params=self.causal_forest_params,
                seed=self.seed,
                name="cost_causal_forest",
            )
            self._cost_ignore_cost.fit(X=X, W=W, Y=C, C=C)
            self._cost_forest = None
            return

        raise ValueError(f"Unsupported cost_mode: {self.cost_mode}")

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        components = self.predict_components(X)
        return components["tau_y_hat"] / components["tau_c_hat_clipped"]

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        ignore_cost = self._require_ignore_cost()
        tau_y_hat = ignore_cost.predict_score(X)

        if self.cost_mode == "zero_control":
            cost_forest = self._require_cost_forest()
            tau_c_hat_raw = cost_forest.predict(X).reshape(-1)
        elif self.cost_mode == "causal_forest":
            cost_ignore_cost = self._require_cost_ignore_cost()
            tau_c_hat_raw = cost_ignore_cost.predict_score(X)
        else:
            raise ValueError(f"Unsupported cost_mode: {self.cost_mode}")

        tau_c_hat_clipped = np.maximum(tau_c_hat_raw, self.eps)
        return {
            "tau_y_hat": tau_y_hat,
            "tau_c_hat_raw": tau_c_hat_raw,
            "tau_c_hat_clipped": tau_c_hat_clipped,
        }

    def _build_cost_forest(self) -> RandomForestRegressor:
        params = dict(self.cost_forest_params)
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 300)),
            min_samples_leaf=int(params.get("min_samples_leaf", 5)),
            max_depth=int(params.get("max_depth", 16)),
            random_state=self.seed,
            n_jobs=-1,
        )

    def _require_ignore_cost(self) -> IgnoreCostBaseline:
        if self._ignore_cost is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._ignore_cost

    def _require_cost_forest(self) -> RandomForestRegressor:
        if self._cost_forest is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._cost_forest

    def _require_cost_ignore_cost(self) -> IgnoreCostBaseline:
        if self._cost_ignore_cost is None:
            raise RuntimeError("Cost causal forest must be fit before prediction.")
        return self._cost_ignore_cost

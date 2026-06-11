from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from stat_paper.methods.base import ScoreMethod


class GrfInstrumentalForestBridge:
    """Thin rpy2 wrapper around grf::instrumental_forest."""

    def __init__(self, forest_params: dict, seed: int) -> None:
        self._forest_params = dict(forest_params)
        self._seed = seed
        self._forest: Any | None = None
        self._setup()

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray,
        W: np.ndarray,
        y_hat: np.ndarray | None = None,
        w_hat: np.ndarray | None = None,
        z_hat: np.ndarray | None = None,
    ) -> None:
        ro = self._ro
        self._base.set_seed(int(self._seed))
        x_r = self._matrix(X)
        kwargs: dict[str, Any] = {
            "X": x_r,
            "Y": ro.FloatVector(np.asarray(Y, dtype=float)),
            "W": ro.FloatVector(np.asarray(C, dtype=float)),
            "Z": ro.FloatVector(np.asarray(W, dtype=float)),
        }
        if y_hat is not None:
            kwargs["Y.hat"] = ro.FloatVector(np.asarray(y_hat, dtype=float))
        if w_hat is not None:
            kwargs["W.hat"] = ro.FloatVector(np.asarray(w_hat, dtype=float))
        if z_hat is not None:
            kwargs["Z.hat"] = ro.FloatVector(np.asarray(z_hat, dtype=float))
        kwargs.update(self._forest_kwargs())
        self._forest = self._grf.instrumental_forest(**kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        forest = self._require_forest()
        pred = self._stats.predict(forest, newdata=self._matrix(X))
        predictions = np.array(pred.rx2("predictions"), dtype=float, copy=True).reshape(-1)
        return predictions

    def _setup(self) -> None:
        self._configure_r_environment()
        try:
            import rpy2.robjects as ro
            from rpy2.robjects.packages import importr
        except ImportError as exc:
            raise RuntimeError("instrumental_forest requires rpy2 to be installed.") from exc

        self._ro = ro
        self._base = importr("base")
        self._stats = importr("stats")
        if not bool(self._base.requireNamespace("grf", quietly=True)[0]):
            raise RuntimeError("instrumental_forest requires the R package 'grf'.")
        self._grf = importr("grf")

    def _configure_r_environment(self) -> None:
        r_home = os.environ.get("R_HOME")
        if not r_home:
            rscript_path = shutil.which("Rscript")
            if rscript_path is None:
                raise RuntimeError("instrumental_forest requires Rscript to be available on PATH.")
            r_home = str(Path(rscript_path).resolve().parent.parent)
            os.environ["R_HOME"] = r_home

        bin_dir = str(Path(r_home) / "bin")
        bin_x64_dir = str(Path(r_home) / "bin" / "x64")
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        # Put bin/x64 first; this is where R.dll and other DLLs live on Windows.
        prefix_parts = [bin_x64_dir, bin_dir]
        cleaned = [part for part in path_parts if part and part not in prefix_parts]
        os.environ["PATH"] = os.pathsep.join(prefix_parts + cleaned)
        if not os.environ.get("R_LIBS_USER"):
            user_profile = os.environ.get("USERPROFILE")
            if user_profile:
                os.environ["R_LIBS_USER"] = str(Path(user_profile) / "Documents" / "R" / "win-library" / "4.5")

    def _forest_kwargs(self) -> dict[str, Any]:
        ro = self._ro
        params = dict(self._forest_params)
        sample_fraction = float(params.get("sample_fraction", 0.5))
        ci_group_size = int(params.get("ci_group_size", 2))
        if sample_fraction >= 0.5 and ci_group_size > 1:
            ci_group_size = 1
        kwargs: dict[str, Any] = {
            "num.trees": int(params.get("n_estimators", 400)),
            "sample.fraction": sample_fraction,
            "min.node.size": int(params.get("min_node_size", 5)),
            "honesty": bool(params.get("honesty", True)),
            "honesty.fraction": float(params.get("honesty_fraction", 0.5)),
            "honesty.prune.leaves": bool(params.get("honesty_prune_leaves", True)),
            "alpha": float(params.get("alpha", 0.05)),
            "imbalance.penalty": float(params.get("imbalance_penalty", 0.0)),
            "ci.group.size": ci_group_size,
            "reduced.form.weight": float(params.get("reduced_form_weight", 0.0)),
            "stabilize.splits": bool(params.get("stabilize_splits", True)),
            "compute.oob.predictions": bool(params.get("compute_oob_predictions", True)),
            "num.threads": int(params.get("n_jobs", -1)),
            "seed": int(self._seed),
        }
        if params.get("mtry") is not None:
            kwargs["mtry"] = int(params["mtry"])
        return kwargs

    def _matrix(self, array: np.ndarray):
        ro = self._ro
        array = np.asarray(array, dtype=float)
        return ro.r.matrix(
            ro.FloatVector(array.reshape(-1)),
            nrow=array.shape[0],
            ncol=array.shape[1],
            byrow=True,
        )

    def _require_forest(self):
        if self._forest is None:
            raise RuntimeError("Instrumental forest must be fit before prediction.")
        return self._forest


@dataclass(slots=True)
class InstrumentalForestMethod(ScoreMethod):
    forest_params: dict
    outcome_forest_params: dict
    cost_forest_params: dict
    propensity_forest_params: dict
    seed: int
    name: str = "instrumental_forest"
    _forest: GrfInstrumentalForestBridge | None = None
    _y_hat_model: RandomForestRegressor | None = None
    _w_hat_model: RandomForestRegressor | None = None
    _z_hat_model: RandomForestClassifier | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        self._y_hat_model = self._build_regressor(self.outcome_forest_params)
        self._w_hat_model = self._build_regressor(self.cost_forest_params)
        self._z_hat_model = self._build_classifier(self.propensity_forest_params)
        self._y_hat_model.fit(X, Y)
        self._w_hat_model.fit(X, C)
        self._z_hat_model.fit(X, W)

        y_hat = self._y_hat_model.predict(X).reshape(-1)
        w_hat = self._w_hat_model.predict(X).reshape(-1)
        z_hat = self._clip_propensity(self._z_hat_model.predict_proba(X)[:, 1])

        self._forest = self._build_forest_bridge()
        self._forest.fit(X=X, Y=Y, C=C, W=W, y_hat=y_hat, w_hat=w_hat, z_hat=z_hat)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        forest = self._require_forest()
        return forest.predict(X).reshape(-1)

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        y_model = self._require_y_hat_model()
        w_model = self._require_w_hat_model()
        z_model = self._require_z_hat_model()
        return {
            "rho_hat": self.predict_score(X),
            "y_hat": y_model.predict(X).reshape(-1),
            "w_hat": w_model.predict(X).reshape(-1),
            "z_hat": self._clip_propensity(z_model.predict_proba(X)[:, 1]),
        }

    def _build_forest_bridge(self) -> GrfInstrumentalForestBridge:
        return GrfInstrumentalForestBridge(forest_params=self.forest_params, seed=self.seed)

    def _build_regressor(self, params: dict) -> RandomForestRegressor:
        max_depth = params.get("max_depth", None)
        max_depth = None if max_depth in (None, "None") else int(max_depth)
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 300)),
            min_samples_leaf=int(params.get("min_samples_leaf", 10)),
            max_depth=max_depth,
            random_state=self.seed,
            n_jobs=-1,
        )

    def _build_classifier(self, params: dict) -> RandomForestClassifier:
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

    def _require_forest(self) -> GrfInstrumentalForestBridge:
        if self._forest is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._forest

    def _require_y_hat_model(self) -> RandomForestRegressor:
        if self._y_hat_model is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._y_hat_model

    def _require_w_hat_model(self) -> RandomForestRegressor:
        if self._w_hat_model is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._w_hat_model

    def _require_z_hat_model(self) -> RandomForestClassifier:
        if self._z_hat_model is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._z_hat_model

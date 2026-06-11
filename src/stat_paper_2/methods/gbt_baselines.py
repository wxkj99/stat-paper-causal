"""LightGBM / HistGBDT-based methods for Paper 2 (Criteo 13.9M scale)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from stat_paper.methods.base import ScoreMethod


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10.0, 10.0)))


@dataclass(slots=True)
class GBTIgnoreCost(ScoreMethod):
    """T-learner: separate HistGBDT for treated/control, CATE = mu_1 - mu_0."""
    max_iter: int = 200
    max_leaf_nodes: int = 63
    learning_rate: float = 0.1
    min_samples_leaf: int = 100
    l2_regularization: float = 1.0
    seed: int = 42
    name: str = "gbt_ignore_cost"
    _model_t: HistGradientBoostingRegressor | None = None
    _model_c: HistGradientBoostingRegressor | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        t_mask = W == 1
        c_mask = W == 0
        common = dict(
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            learning_rate=self.learning_rate,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=self.seed,
            early_stopping=False,
        )
        self._model_t = HistGradientBoostingRegressor(**common)
        self._model_c = HistGradientBoostingRegressor(**common)
        self._model_t.fit(X[t_mask], Y[t_mask])
        self._model_c.fit(X[c_mask], Y[c_mask])

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["cate"]

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        mu_t = self._model_t.predict(X)
        mu_c = self._model_c.predict(X)
        return {"cate": mu_t - mu_c, "mu_t": mu_t, "mu_c": mu_c}


@dataclass(slots=True)
class GBTDirectRatio(ScoreMethod):
    """Direct ratio: two HistGBDT for Y and C, score = E[Y|X] / E[C|X]."""
    max_iter: int = 200
    max_leaf_nodes: int = 63
    learning_rate: float = 0.1
    min_samples_leaf: int = 100
    l2_regularization: float = 1.0
    eps: float = 0.0005
    seed: int = 42
    name: str = "gbt_direct_ratio"
    _model_y: HistGradientBoostingRegressor | None = None
    _model_c: HistGradientBoostingRegressor | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        common = dict(
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            learning_rate=self.learning_rate,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=self.seed,
            early_stopping=False,
        )
        self._model_y = HistGradientBoostingRegressor(**common)
        self._model_c = HistGradientBoostingRegressor(**common)
        self._model_y.fit(X, Y)
        self._model_c.fit(X, C)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        comp = self.predict_components(X)
        return comp["y_hat"] / comp["c_hat_clipped"]

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        y_hat = self._model_y.predict(X)
        c_hat = self._model_c.predict(X)
        c_hat_clipped = np.maximum(c_hat, self.eps)
        return {"y_hat": y_hat, "c_hat": c_hat, "c_hat_clipped": c_hat_clipped}


@dataclass(slots=True)
class GBTDirectROI(ScoreMethod):
    """LightGBM with DRP custom objective."""
    num_leaves: int = 255
    learning_rate: float = 0.05
    num_boost_round: int = 1000
    min_child_samples: int = 100
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 5
    early_stopping_rounds: int = 50
    val_fraction: float = 0.2
    seed: int = 42
    name: str = "gbt_direct_roi"
    _model: object | None = None
    _best_iteration: int = 0

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray,
            P: np.ndarray | None = None) -> None:
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split

        X = np.asarray(X, dtype=np.float32)
        W = W.astype(np.float64)
        Y = Y.astype(np.float64)
        C = C.astype(np.float64)

        # Validation split
        idx = np.arange(len(W))
        if len(idx) > 100 and self.val_fraction > 0:
            tr_idx, val_idx = train_test_split(
                idx, test_size=self.val_fraction, random_state=self.seed, stratify=W,
            )
        else:
            tr_idx, val_idx = idx, np.array([], dtype=int)

        # Slice to training subset for the objective closure
        W_tr, Y_tr, C_tr = W[tr_idx], Y[tr_idx], C[tr_idx]

        def _drp_objective(preds, _data):
            s = np.asarray(preds, dtype=np.float64)
            sig = _sigmoid(s)
            sign = -(2.0 * W_tr - 1.0)  # -1 treated, +1 control
            grad = sign * (Y_tr - C_tr * sig)
            hess = np.maximum(C_tr * sig * (1.0 - sig), 1e-8)
            return grad.astype(np.float64), hess.astype(np.float64)

        lgb_train = lgb.Dataset(X[tr_idx], label=np.zeros(len(tr_idx)))

        valid_sets = None
        feval_list = None
        callbacks = [lgb.log_evaluation(0)]

        if len(val_idx) > 0:
            W_val, Y_val, C_val = W[val_idx], Y[val_idx], C[val_idx]
            lgb_val = lgb.Dataset(X[val_idx], label=np.zeros(len(val_idx)), reference=lgb_train)
            valid_sets = [lgb_val]

            def _drp_eval(preds, _data):
                s = np.asarray(preds, dtype=np.float64)
                terms = Y_val * s - C_val * np.logaddexp(0, s)
                loss = -np.mean(terms[W_val == 1]) + np.mean(terms[W_val == 0])
                return "drp_loss", float(loss), False

            feval_list = [_drp_eval]
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds))

        params = dict(
            objective=_drp_objective,
            metric="None",
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            feature_fraction=self.feature_fraction,
            bagging_fraction=self.bagging_fraction,
            bagging_freq=self.bagging_freq,
            verbose=-1,
            seed=self.seed,
        )

        self._model = lgb.train(
            params, lgb_train,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets, valid_names=["val"],
            feval=feval_list,
            callbacks=callbacks,
        )
        self._best_iteration = getattr(self._model, "best_iteration", self.num_boost_round)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["score"]

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        logits = self._model.predict(np.asarray(X, dtype=np.float32))
        return {
            "score": logits,
            "score_logit": logits,
        }

    def get_artifacts(self) -> dict[str, pd.DataFrame | dict[str, float | int | str]]:
        return {"summary": {
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "best_iteration": self._best_iteration,
        }}

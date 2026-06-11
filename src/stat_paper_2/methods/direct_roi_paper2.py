from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from stat_paper.methods.base import ScoreMethod


class _LinearHead(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.layer = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x).squeeze(-1)


class _MLPHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


@dataclass(slots=True)
class DirectROIPaper2Method(ScoreMethod):
    model_type: str
    hidden_dims: list[int]
    dropout: float
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    patience: int
    val_fraction: float
    seed: int
    cost_eps: float = 0.0  # add to all C values before scaling; 0 = off (paper default)
    group_weight_mode: str = "none"  # "none" | "ipw"; treated uses 1/p(x), control uses 1/(1-p(x))
    skip_zero: bool = False  # skip samples where y=0 and c=0 (no gradient contribution)
    min_lr_ratio: float = 0.01
    name: str = "direct_roi_paper2"
    _model: nn.Module | None = None
    _device: torch.device | None = None
    _x_mean: np.ndarray | None = None
    _x_scale: np.ndarray | None = None
    _y_scale: float | None = None
    _c_scale: float | None = None
    _history: list[dict[str, float | int]] | None = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray,
            P: np.ndarray | None = None) -> None:
        X = np.asarray(X, dtype=np.float32)
        W = np.asarray(W, dtype=np.int64).reshape(-1)
        Y = np.asarray(Y, dtype=np.float32).reshape(-1)
        C = np.asarray(C, dtype=np.float32).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if not (len(X) == len(W) == len(Y) == len(C)):
            raise ValueError("X, W, Y, and C must have the same length.")
        if set(np.unique(W).tolist()) != {0, 1}:
            raise ValueError("DirectROIPaper2Method requires binary treatment labels {0,1}.")

        train_idx, val_idx = self._make_validation_split(W)
        X_fit = X[train_idx]
        Y_fit = Y[train_idx]
        C_fit = C[train_idx]

        self._x_mean = X_fit.mean(axis=0)
        self._x_scale = X_fit.std(axis=0)
        self._x_scale[self._x_scale < 1e-6] = 1.0
        C_for_scale = C + self.cost_eps if self.cost_eps > 0 else C
        shared_scale = self._compute_shared_scale(Y_fit, C_for_scale)
        self._y_scale = shared_scale
        self._c_scale = shared_scale

        X_scaled = self._transform_features(X)
        Y_scaled = self._scale_target(Y, shared_scale)
        C_scaled = self._scale_target(C_for_scale, shared_scale)

        self._model = self._build_model(input_dim=X.shape[1])
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = self._model.to(self._device)
        optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        warmup_epochs = max(1, self.epochs // 20)
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=self.epochs - warmup_epochs,
            eta_min=self.lr * self.min_lr_ratio,
        )
        scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])

        X_tensor = torch.from_numpy(X_scaled).to(self._device)
        W_tensor = torch.from_numpy(W).to(self._device)
        Y_tensor = torch.from_numpy(Y_scaled).to(self._device)
        C_tensor = torch.from_numpy(C_scaled).to(self._device)

        train_treated, train_control = self._split_group_tensors(
            X_tensor[train_idx],
            W_tensor[train_idx],
            Y_tensor[train_idx],
            C_tensor[train_idx],
        )

        # Build IPW weights with clipping for stability.
        use_ipw = self.group_weight_mode == "ipw" and P is not None
        if use_ipw:
            P_arr = np.asarray(P, dtype=np.float32).reshape(-1)
            P_clipped = np.clip(P_arr, 0.05, 0.95)
            treated_ipw_all = (1.0 / P_clipped).astype(np.float32)
            control_ipw_all = (1.0 / (1.0 - P_clipped)).astype(np.float32)
            # Normalize per-group so the mean weight per group = 1
            treated_ipw = treated_ipw_all[train_idx][W[train_idx] == 1]
            control_ipw = control_ipw_all[train_idx][W[train_idx] == 0]
            treated_ipw_t = torch.from_numpy(treated_ipw / treated_ipw.mean()).to(self._device)
            control_ipw_t = torch.from_numpy(control_ipw / control_ipw.mean()).to(self._device)
        else:
            treated_ipw_t = control_ipw_t = None

        if val_idx.size > 0:
            val_treated, val_control = self._split_group_tensors(
                X_tensor[val_idx],
                W_tensor[val_idx],
                Y_tensor[val_idx],
                C_tensor[val_idx],
            )
            if use_ipw:
                val_t_ipw = treated_ipw_all[val_idx][W[val_idx] == 1]
                val_c_ipw = control_ipw_all[val_idx][W[val_idx] == 0]
                val_treated_ipw = torch.from_numpy(val_t_ipw / val_t_ipw.mean()).to(self._device)
                val_control_ipw = torch.from_numpy(val_c_ipw / val_c_ipw.mean()).to(self._device)
            else:
                val_treated_ipw = val_control_ipw = None
        else:
            val_treated = val_control = None
            val_treated_ipw = val_control_ipw = None

        best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        history: list[dict[str, float | int]] = []
        generator = torch.Generator(self._device).manual_seed(self.seed)

        for epoch in range(1, self.epochs + 1):
            self._model.train()
            train_loss = self._run_epoch(
                treated=train_treated,
                control=train_control,
                optimizer=optimizer,
                generator=generator,
                treated_ipw=treated_ipw_t,
                control_ipw=control_ipw_t,
            )
            if val_treated is not None:
                val_loss = self._evaluate_group_loss(
                    val_treated, val_control, val_treated_ipw, val_control_ipw
                )
            elif train_loss is not None:
                val_loss = train_loss
            else:
                val_loss = float("inf")
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float("nan") if train_loss is None else float(train_loss),
                    "val_loss": float(val_loss),
                }
            )
            if val_loss + 1e-6 < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break
            scheduler.step()

        self._model.load_state_dict(best_state)
        self._history = history

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["roi_hat"]

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        model = self._require_model()
        X_scaled = self._transform_features(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            logits = model(torch.from_numpy(X_scaled).to(self._device)).cpu().numpy().reshape(-1)
            logits = np.clip(logits, -10.0, 10.0)
        roi_hat = np.empty_like(logits)
        non_negative = logits >= 0
        roi_hat[non_negative] = 1.0 / (1.0 + np.exp(-logits[non_negative]))
        exp_logits = np.exp(logits[~non_negative])
        roi_hat[~non_negative] = exp_logits / (1.0 + exp_logits)
        return {
            "score_logit": logits,
            "roi_hat": roi_hat,
        }

    def get_artifacts(self) -> dict[str, pd.DataFrame | dict[str, float | int | str]]:
        history = pd.DataFrame(self._history or [])
        scaling = {
            "model_type": self.model_type,
            "y_scale": float(self._y_scale or 0.0),
            "c_scale": float(self._c_scale or 0.0),
            "cost_eps": float(self.cost_eps),
            "device": str(self._device),
        }
        return {
            "training_history": history,
            "scaling": scaling,
        }

    def _build_model(self, input_dim: int) -> nn.Module:
        torch.manual_seed(self.seed)
        if self.model_type == "linear":
            return _LinearHead(input_dim)
        if self.model_type == "mlp":
            return _MLPHead(input_dim=input_dim, hidden_dims=self.hidden_dims, dropout=self.dropout)
        raise ValueError(f"Unsupported model_type: {self.model_type}")

    def _make_validation_split(self, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        indices = np.arange(len(W))
        if len(indices) < 10 or self.val_fraction <= 0:
            return indices, np.array([], dtype=int)
        try:
            train_idx, val_idx = train_test_split(
                indices,
                test_size=self.val_fraction,
                random_state=self.seed,
                stratify=W,
            )
        except ValueError:
            return indices, np.array([], dtype=int)
        return np.asarray(train_idx, dtype=int), np.asarray(val_idx, dtype=int)

    def _compute_shared_scale(self, Y: np.ndarray, C: np.ndarray) -> float:
        y_p99 = float(np.quantile(np.clip(Y, 0.0, None), 0.99))
        c_p99 = float(np.quantile(np.clip(C, 0.0, None), 0.99))
        return max(y_p99, c_p99, 1e-8)

    def _scale_target(self, target: np.ndarray, scale: float) -> np.ndarray:
        clipped = np.clip(target, a_min=0.0, a_max=scale)
        return (clipped / scale).astype(np.float32)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        mean = self._require_array(self._x_mean, "feature mean")
        scale = self._require_array(self._x_scale, "feature scale")
        return ((X - mean) / scale).astype(np.float32)

    def _split_group_tensors(
        self,
        X: torch.Tensor,
        W: torch.Tensor,
        Y: torch.Tensor,
        C: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        treated_mask = W == 1
        control_mask = W == 0
        if treated_mask.sum().item() == 0 or control_mask.sum().item() == 0:
            raise ValueError("Both treatment groups must be present.")
        treated = (X[treated_mask], Y[treated_mask], C[treated_mask])
        control = (X[control_mask], Y[control_mask], C[control_mask])
        return treated, control

    def _run_epoch(
        self,
        treated: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        control: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        generator: torch.Generator,
        treated_ipw: torch.Tensor | None = None,
        control_ipw: torch.Tensor | None = None,
    ) -> float | None:
        treated_x, treated_y, treated_c = treated
        control_x, control_y, control_c = control
        treated_perm = torch.randperm(
            len(treated_x),
            generator=generator,
            device=treated_x.device,
        )
        control_perm = torch.randperm(
            len(control_x),
            generator=generator,
            device=control_x.device,
        )
        batch_size = max(1, self.batch_size)
        n_steps = max(
            int(np.ceil(len(treated_x) / batch_size)),
            int(np.ceil(len(control_x) / batch_size)),
        )
        losses = []
        for step in range(n_steps):
            t_start = (step * batch_size) % len(treated_x)
            c_start = (step * batch_size) % len(control_x)
            t_idx = treated_perm[t_start : min(t_start + batch_size, len(treated_x))]
            c_idx = control_perm[c_start : min(c_start + batch_size, len(control_x))]
            if len(t_idx) == 0:
                t_idx = treated_perm[: min(batch_size, len(treated_x))]
            if len(c_idx) == 0:
                c_idx = control_perm[: min(batch_size, len(control_x))]

            optimizer.zero_grad()

            if self.skip_zero:
                # Pre-filter: skip samples where y=0 AND c=0 (zero gradient).
                # Forward pass only active samples for speed.
                t_active = (treated_y[t_idx] > 0) | (treated_c[t_idx] > 0)
                c_active = (control_y[c_idx] > 0) | (control_c[c_idx] > 0)
                if t_active.sum() == 0 or c_active.sum() == 0:
                    continue
                t_idx_f = t_idx[t_active]
                c_idx_f = c_idx[c_active]
                n_t_orig = len(t_idx)
                n_c_orig = len(c_idx)
                t_w = treated_ipw[t_idx_f] if treated_ipw is not None else None
                c_w = control_ipw[c_idx_f] if control_ipw is not None else None
                t_w_sum_orig = treated_ipw[t_idx].sum() if treated_ipw is not None else None
                c_w_sum_orig = control_ipw[c_idx].sum() if control_ipw is not None else None
                loss = self._group_loss(
                    self._model(treated_x[t_idx_f]),
                    treated_y[t_idx_f],
                    treated_c[t_idx_f],
                    self._model(control_x[c_idx_f]),
                    control_y[c_idx_f],
                    control_c[c_idx_f],
                    treated_weights=t_w,
                    control_weights=c_w,
                    treated_denom=n_t_orig,
                    control_denom=n_c_orig,
                    treated_weight_denom=t_w_sum_orig,
                    control_weight_denom=c_w_sum_orig,
                )
            else:
                t_w = treated_ipw[t_idx] if treated_ipw is not None else None
                c_w = control_ipw[c_idx] if control_ipw is not None else None
                loss = self._group_loss(
                    self._model(treated_x[t_idx]),
                    treated_y[t_idx],
                    treated_c[t_idx],
                    self._model(control_x[c_idx]),
                    control_y[c_idx],
                    control_c[c_idx],
                    treated_weights=t_w,
                    control_weights=c_w,
                )

            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        if not losses:
            return None
        return float(np.mean(losses))

    def _evaluate_group_loss(
        self,
        treated: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        control: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        treated_ipw: torch.Tensor | None = None,
        control_ipw: torch.Tensor | None = None,
    ) -> float:
        if treated is None or control is None:
            return float("nan")
        model = self._require_model()
        model.eval()
        with torch.no_grad():
            treated_x, treated_y, treated_c = treated
            control_x, control_y, control_c = control
            loss = self._group_loss(
                model(treated_x),
                treated_y,
                treated_c,
                model(control_x),
                control_y,
                control_c,
                treated_weights=treated_ipw,
                control_weights=control_ipw,
            )
        return float(loss.cpu().item())

    def _group_loss(
        self,
        treated_logits: torch.Tensor,
        treated_y: torch.Tensor,
        treated_c: torch.Tensor,
        control_logits: torch.Tensor,
        control_y: torch.Tensor,
        control_c: torch.Tensor,
        treated_weights: torch.Tensor | None = None,
        control_weights: torch.Tensor | None = None,
        treated_denom: int | None = None,
        control_denom: int | None = None,
        treated_weight_denom: torch.Tensor | None = None,
        control_weight_denom: torch.Tensor | None = None,
    ) -> torch.Tensor:
        treated_term = self._roi_term(treated_logits, treated_y, treated_c)
        control_term = self._roi_term(control_logits, control_y, control_c)
        if treated_weights is not None:
            # When skip_zero: normalize by original weight sum, not filtered
            denom = treated_weight_denom if treated_weight_denom is not None else treated_weights.sum()
            treated_term = (treated_term * treated_weights).sum() / denom
        else:
            # When skip_zero: normalize by original batch size, not filtered
            denom = treated_denom if treated_denom is not None else len(treated_logits)
            treated_term = treated_term.sum() / denom
        if control_weights is not None:
            denom = control_weight_denom if control_weight_denom is not None else control_weights.sum()
            control_term = (control_term * control_weights).sum() / denom
        else:
            denom = control_denom if control_denom is not None else len(control_logits)
            control_term = control_term.sum() / denom
        return -(treated_term - control_term)

    def _roi_term(self, logits: torch.Tensor, reward: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
        logits = torch.clamp(logits, -10.0, 10.0)
        return reward * logits - cost * F.softplus(logits)

    def _require_model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError("Method must be fit before prediction.")
        return self._model

    def _require_array(self, value: np.ndarray | None, name: str) -> np.ndarray:
        if value is None:
            raise RuntimeError(f"Missing {name}; fit must be called first.")
        return value

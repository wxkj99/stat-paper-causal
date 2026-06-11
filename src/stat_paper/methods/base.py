from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class ScoreMethod(ABC):
    """Common interface for score-based treatment ranking methods."""

    name: str

    @abstractmethod
    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray, C: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict_score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def get_artifacts(self) -> dict[str, pd.DataFrame | dict[str, float | int | str]]:
        return {}

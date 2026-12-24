"""PCA with numpy only."""
from __future__ import annotations

import numpy as np


class PCA:
    """Linear projection ``(X - mean) @ components.T``.

    Create it with ``PCA.fit(X, dim)`` or from saved arrays with ``PCA(components, mean)``.
    """

    def __init__(self, components: np.ndarray, mean: np.ndarray):
        self.components = np.asarray(components, np.float32)  # (dim, D)
        self.mean = np.asarray(mean, np.float32).reshape(-1)  # (D,)
        if self.components.ndim != 2 or self.components.shape[1] != self.mean.shape[0]:
            raise ValueError("components must be (dim, D) and mean (D,)")

    @property
    def dim(self) -> int:
        return self.components.shape[0]

    @classmethod
    def fit(cls, X: np.ndarray, dim: int = 128) -> PCA:
        """Fit on the rows of X with an SVD of the centred matrix. For a large collection, a random sample is enough."""
        X = np.asarray(X, np.float32)
        if X.ndim != 2 or not 1 <= dim <= min(X.shape):
            raise ValueError(f"dim must be between 1 and min(X.shape); got dim={dim}, X.shape={X.shape}")
        mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
        vt = vt[:dim]
        # the sign of a singular vector is arbitrary: fix it so that a fit is reproducible
        sign = np.sign(vt[np.arange(dim), np.abs(vt).argmax(axis=1)])
        return cls(vt * sign[:, None], mean)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, np.float32) - self.mean) @ self.components.T

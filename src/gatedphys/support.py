"""A fixed support kernel on standardised inputs (theory_v2 Section 3.3).

kappa(x) = exp(-((d_k(x) / q - 1)_+)^2 / (2 s^2)), with d_k the distance to
the k-th nearest reference row and q the `q`-quantile of the leave-one-out
k-th neighbour distances inside the reference set. kappa is 1 inside that
radius and decays to 0 away from the training inputs. scikit-learn's
`NearestNeighbors` is used when installed, otherwise a chunked NumPy search.
"""

from __future__ import annotations

import numpy as np
from torch import nn

CHUNK = 4096


def _knn_numpy(ref: np.ndarray, xs: np.ndarray, k: int) -> np.ndarray:
    """Sorted distances to the k nearest rows of `ref`, (n, k)."""
    out = np.empty((len(xs), k))
    rr = (ref**2).sum(1)
    for i in range(0, len(xs), CHUNK):
        b = xs[i : i + CHUNK]
        d2 = (b**2).sum(1)[:, None] + rr[None, :] - 2 * b @ ref.T
        d = np.sqrt(np.maximum(d2, 0.0))
        out[i : i + CHUNK] = np.sort(np.partition(d, k - 1, axis=1)[:, :k], axis=1)
    return out


class SupportKernel(nn.Module):
    """kappa in [0, 1] from nearest-neighbour distances; no trainable parameter."""

    def __init__(self, k: int = 10, q: float = 0.99, s: float = 0.5, n_ref: int = 2048):
        super().__init__()
        self.k, self.q, self.s, self.n_ref = k, q, s, n_ref
        self.ref: np.ndarray | None = None
        self.radius = 1.0
        self._nn = None
        self._k = k

    def fit(self, xs_train: np.ndarray, seed: int = 0) -> None:
        """Keep at most `n_ref` rows (seeded) and set the radius."""
        xs = np.asarray(xs_train, float)
        if len(xs) > self.n_ref:
            xs = xs[np.random.default_rng(seed).choice(len(xs), self.n_ref, replace=False)]
        self.ref = xs
        self._k = max(1, min(self.k, len(xs) - 1))
        try:
            from sklearn.neighbors import NearestNeighbors

            self._nn = NearestNeighbors(n_neighbors=self._k + 1, n_jobs=1).fit(xs)
        except ImportError:
            self._nn = None
        d = self._distances(xs, self._k + 1)[:, self._k]  # self excluded
        self.radius = max(float(np.quantile(d, self.q)), 1e-12)

    def _distances(self, xs: np.ndarray, k: int) -> np.ndarray:
        assert self.ref is not None
        if self._nn is None:
            return _knn_numpy(self.ref, xs, k)
        import sklearn

        out = np.empty((len(xs), k))
        with sklearn.config_context(working_memory=64):
            for i in range(0, len(xs), CHUNK):
                out[i : i + CHUNK] = self._nn.kneighbors(xs[i : i + CHUNK], k)[0]
        return out

    def distance(self, xs: np.ndarray) -> np.ndarray:
        """Distance to the k-th nearest reference row, (n,)."""
        return self._distances(np.asarray(xs, float), self._k)[:, self._k - 1]

    def __call__(self, xs: np.ndarray) -> np.ndarray:  # type: ignore[override]
        """kappa for standardised inputs `xs`, (n, 1); ones before `fit`."""
        xs = np.asarray(xs, float)
        if self.ref is None:
            return np.ones((len(xs), 1))
        z = np.maximum(self.distance(xs) / self.radius - 1.0, 0.0)
        return np.exp(-(z**2) / (2 * self.s**2))[:, None]

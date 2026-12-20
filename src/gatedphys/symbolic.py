"""Sparse symbolic corrections of a physics prior (stage A of DESIGN_V2).

A `Library` is a list of named candidate terms. `SymbolicPhysics` adds a
sparse linear combination of them to the prior's output (output
placement); `SymbolicODE` adds it to the right-hand side of the prior's ODE
before the RK4 step (RHS placement). The coefficients `xi` are in the units
of the target or of the governing equation.

`identify` selects the active terms and fits the physical parameters with
them: thresholded least squares steps on the residual, with the parameter
tangent projected out (`stlsq_step`), from several thresholds; then a
Levenberg-Marquardt fit of each candidate support (`fit_support`) and a
unit-level cross-validated choice. Every cross-validation fit reruns the
discovery on the fold's complement, starting from the prior's initial
values (protocol amendment 1, A4).

pysindy (enumeration of polynomial terms, STLSQ) is optional: without it
the same enumeration and an equivalent NumPy STLSQ are used.
"""

from __future__ import annotations

import copy
import functools
import itertools
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from scipy import stats
from torch import nn

from .physics import ODEPhysics, Physics, rk4_integrate
from .utils import DTYPE, get_logger

if TYPE_CHECKING:
    from .models import ModelConfig
    from .tasks.base import Task

log = get_logger("symbolic")

Tensor = torch.Tensor
FeatureFn = Callable[[Tensor, Tensor, float, dict[str, Tensor]], Tensor]
F64 = torch.float64


# ---------------------------------------------------------------- library
@dataclass(frozen=True)
class Feature:
    """A candidate term. `fn(z, x, tau, p)` returns shape (n,): `z` is the
    RK4 state (RHS placement) or the standardised library columns of `x`
    (output placement), `tau` the time within the step, `p` the prior's
    parameters; under output placement `p["_P"]` is the prior's output."""

    name: str
    fn: FeatureFn


class Library:
    """Named features acting on `targets` (state or output indices).

    `allowed[t, f]` says whether feature `f` may enter target `t`; `without`
    switches entries off. Under output placement, `std_cols` are the input
    columns that form `z`, standardised with statistics set by
    `with_stats` from the rows the fit uses.
    """

    def __init__(
        self,
        features: Sequence[Feature],
        placement: Literal["rhs", "output"],
        targets: Sequence[int],
        target_names: Sequence[str],
        std_cols: Sequence[int] | None = None,
        allowed: np.ndarray | None = None,
    ):
        self.features = list(features)
        self.placement = placement
        self.targets = list(targets)
        self.target_names = list(target_names)
        self.std_cols = None if std_cols is None else list(std_cols)
        n = 0 if self.std_cols is None else len(self.std_cols)
        self.mu = np.zeros(n)
        self.sd = np.ones(n)
        shape = (len(self.targets), len(self.features))
        self.allowed = np.ones(shape, bool) if allowed is None else np.asarray(allowed, bool).copy()

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def n_targets(self) -> int:
        return len(self.targets)

    def flat_names(self) -> list[str]:
        """ "target:feature" for every entry, target-major."""
        return [f"{t}:{f}" for t in self.target_names for f in self.names]

    def __call__(
        self, z: Tensor, x: Tensor, tau: float, p: dict[str, Tensor], feats: Sequence[int] | None = None
    ) -> Tensor:
        fs = self.features if feats is None else [self.features[i] for i in feats]
        return torch.stack([f.fn(z, x, tau, p) for f in fs], dim=1)

    def output_features(
        self, x: Tensor, P: Tensor, p: dict[str, Tensor], feats: Sequence[int] | None = None
    ) -> Tensor:
        """Features under output placement, (n, n_features) or (n, len(feats))."""
        if self.std_cols is None:
            z = x
        else:
            mu = torch.as_tensor(self.mu, dtype=x.dtype)
            sd = torch.as_tensor(self.sd, dtype=x.dtype)
            z = (x[:, self.std_cols] - mu) / sd
        return self(z, x, 0.0, {**p, "_P": P}, feats)

    def copy(self) -> Library:
        return copy.copy(self)

    def without(self, flat_names: set[str]) -> Library:
        """A copy with the given "target:feature" entries switched off."""
        out = self.copy()
        out.allowed = self.allowed.copy()
        for k, name in enumerate(self.flat_names()):
            if name in flat_names:
                out.allowed.flat[k] = False
        return out

    def with_stats(self, x: np.ndarray) -> Library:
        """A copy whose `z` is standardised with the mean and sd of `x`."""
        if self.std_cols is None:
            return self
        out = self.copy()
        cols = np.asarray(x, float)[:, self.std_cols]
        out.mu = cols.mean(0)
        out.sd = np.maximum(cols.std(0), 1e-12)
        return out


def _power_names(names: Sequence[str], powers: np.ndarray) -> list[str]:
    out = []
    for pw in powers:
        parts = [n if k == 1 else f"{n}^{k}" for n, k in zip(names, pw, strict=True) if k > 0]
        out.append(" ".join(parts))
    return out


def polynomial_powers(n_vars: int, degree: int) -> np.ndarray:
    """Power vectors of all monomials of degree 1..degree, in the order of
    `pysindy.PolynomialLibrary(include_bias=False)` when it is installed."""
    try:
        import pysindy as ps

        lib = ps.PolynomialLibrary(degree=degree, include_bias=False).fit(np.zeros((3, n_vars)))
        return np.asarray(lib.powers_, int)
    except ImportError:
        rows = []
        for d in range(1, degree + 1):
            for combo in itertools.combinations_with_replacement(range(n_vars), d):
                rows.append(np.bincount(combo, minlength=n_vars))
        return np.asarray(rows, int)


def polynomial_features(
    cols: Sequence[int],
    names: Sequence[str],
    degree: int,
    source: Literal["z", "x"] = "z",
    transforms: Sequence[Callable[[Tensor], Tensor]] | None = None,
) -> list[Feature]:
    """Monomials up to `degree` in the columns `cols` of `z` or `x`, each
    column optionally passed through `transforms[j]` first."""
    powers = polynomial_powers(len(cols), degree)
    feats = []
    for pw, nm in zip(powers, _power_names(names, powers), strict=True):
        terms = [(j, int(k)) for j, k in enumerate(pw) if k]

        def fn(z: Tensor, x: Tensor, tau: float, p: dict[str, Tensor], terms=terms) -> Tensor:
            src = z if source == "z" else x
            out: Tensor | None = None
            for j, k in terms:
                v = src[:, cols[j]]
                if transforms is not None:
                    v = transforms[j](v)
                v = v if k == 1 else v**k
                out = v if out is None else out * v
            assert out is not None
            return out

        feats.append(Feature(nm, fn))
    return feats


def _prior_power(z: Tensor, x: Tensor, tau: float, p: dict[str, Tensor], j: int, k: int) -> Tensor:
    return p["_P"][:, j] ** k


def default_library(task: Task) -> Library:
    """Output placement: degree-2 polynomial in the standardised
    `task.library_cols` (default the first min(d_in, 6) inputs), plus the
    prior's output and its square for every output."""
    data = task.load()
    d_in, d_out = data.x.shape[1], data.y.shape[1]
    cols = list(task.library_cols) if task.library_cols is not None else list(range(min(d_in, 6)))
    xn = data.x_names or [f"x{i}" for i in range(d_in)]
    yn = data.y_names or [f"y{j}" for j in range(d_out)]
    feats = polynomial_features(list(range(len(cols))), [xn[c] for c in cols], 2, source="z")
    for j in range(d_out):
        tag = "P" if d_out == 1 else f"P_{yn[j]}"
        feats.append(Feature(tag, functools.partial(_prior_power, j=j, k=1)))
        feats.append(Feature(f"{tag}^2", functools.partial(_prior_power, j=j, k=2)))
    return Library(feats, "output", list(range(d_out)), yn, std_cols=cols)


def flatten_terms(terms: dict[str, dict[str, float]]) -> dict[str, float]:
    """{target: {feature: c}} to {"target:feature": c}."""
    return {f"{t}:{f}": float(c) for t, fs in terms.items() for f, c in fs.items()}


# ------------------------------------------------------- symbolic physics
def _scatter(cols: Tensor, targets: Sequence[int], d: int, like: Tensor) -> Tensor:
    """(n, len(targets)) into (n, d) at `targets`, without in-place writes."""
    zero = torch.zeros_like(like[:, 0])
    pos = {t: k for k, t in enumerate(targets)}
    return torch.stack([cols[:, pos[j]] if j in pos else zero for j in range(d)], dim=1)


class SymbolicPhysics(Physics):
    """Output placement: M(x) = P(x) + S(x), S = scatter(Phi(x) (xi * mask)^T).

    The base prior is a submodule, so its raw parameters and learnable flags
    are shared; physical parameters are read from it.
    """

    mask: Tensor

    def __init__(self, base: Physics, library: Library | None):
        super().__init__()
        self.base = base
        self.library = library
        nt, nf = (library.n_targets, library.n_features) if library is not None else (0, 0)
        self.xi = nn.Parameter(torch.zeros(nt, nf, dtype=DTYPE), requires_grad=False)
        self.register_buffer("mask", torch.zeros(nt, nf, dtype=torch.bool))
        self.theta_init = {n: float(v.detach()) for n, v in base.raw.items()}

    # parameters are the base's
    def p(self, name: str) -> Tensor:
        return self.base.p(name)

    def params(self) -> dict[str, Tensor]:
        return self.base.params()

    def physical_parameters(self) -> dict[str, float]:
        return self.base.physical_parameters()

    def learnable_names(self) -> list[str]:
        return self.base.learnable_names()

    def base_params(self, raw: dict[str, Tensor] | None = None) -> dict[str, Tensor]:
        """Natural parameter values, with raw values overridden by `raw`."""
        if not raw:
            return self.base.params()
        out = {}
        for n, spec in self.base._specs.items():
            v = raw.get(n, self.base.raw[n])
            if spec.positive:
                v = torch.exp(v)
            if spec.bounds is not None:
                v = v.clamp(*spec.bounds)
            out[n] = v
        return out

    def _base_out(self, x: Tensor, raw: dict[str, Tensor] | None) -> Tensor:
        if not raw:
            return self.base(x)
        return torch.func.functional_call(self.base, {f"raw.{k}": v for k, v in raw.items()}, (x,))

    def _weights(self, xi: Tensor | None) -> Tensor:
        return self.xi * self.mask if xi is None else xi

    def _active(self, xi: Tensor | None, library: Library | None) -> bool:
        lib = library if library is not None else self.library
        if lib is None or lib.n_features == 0:
            return False
        return xi is not None or bool(self.mask.any())

    def _feats(self, xi: Tensor | None, feats: Sequence[int] | None) -> list[int] | None:
        """Features to evaluate: `feats`, else those with an active entry."""
        if feats is not None:
            return list(feats)
        if xi is None:
            return np.flatnonzero(self.mask.numpy().any(0)).tolist()
        return None

    def evaluate_parts(
        self,
        x: Tensor,
        raw: dict[str, Tensor] | None = None,
        xi: Tensor | None = None,
        library: Library | None = None,
        feats: Sequence[int] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """(P, M) at raw parameters `raw` and full coefficients `xi`
        (n_targets, n_features); None means the module's own values.
        `feats` restricts the library to features whose coefficients may be
        non-zero (a speed-up; the result is the same)."""
        P = self._base_out(x, raw)
        if not self._active(xi, library):
            return P, P
        lib = library if library is not None else self.library
        assert lib is not None
        fi = self._feats(xi, feats)
        W = self._weights(xi).to(P.dtype)
        if fi is not None:
            if not fi:
                return P, P
            W = W[:, fi]
        Phi = lib.output_features(x, P, self.base_params(raw), fi)
        return P, P + _scatter(Phi @ W.T, lib.targets, P.shape[1], P)

    def evaluate(self, x: Tensor, **kw: Any) -> Tensor:
        return self.evaluate_parts(x, **kw)[1]

    def forward(self, x: Tensor) -> Tensor:
        return self.evaluate_parts(x)[1]

    def parts(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(P, S) with S = M - P."""
        P, M = self.evaluate_parts(x)
        return P, M - P

    def terms(self) -> dict[str, dict[str, float]]:
        """Active terms, {target: {feature: coefficient}}."""
        if self.library is None:
            return {}
        out: dict[str, dict[str, float]] = {}
        W = (self.xi * self.mask).detach().numpy()
        m = self.mask.numpy()
        for t, tn in enumerate(self.library.target_names):
            for f, fn in enumerate(self.library.names):
                if m[t, f]:
                    out.setdefault(tn, {})[fn] = float(W[t, f])
        return out


class SymbolicODE(SymbolicPhysics):
    """RHS placement: the field is base.rhs + scatter(Phi(s, x, tau, p) (xi * mask)^T),
    integrated with the base's RK4 settings."""

    base: ODEPhysics

    def evaluate_parts(
        self,
        x: Tensor,
        raw: dict[str, Tensor] | None = None,
        xi: Tensor | None = None,
        library: Library | None = None,
        feats: Sequence[int] | None = None,
    ) -> tuple[Tensor, Tensor]:
        b = self.base
        p = self.base_params(raw)
        P = rk4_integrate(b.rhs, x, b.state_cols, b.dt, b.substeps, p)
        if not self._active(xi, library):
            return P, P
        lib = library if library is not None else self.library
        assert lib is not None
        fi = self._feats(xi, feats)
        W = self._weights(xi).to(P.dtype)
        if fi is not None:
            if not fi:
                return P, P
            W = W[:, fi]
        d = len(b.state_cols)

        def rhs(s: Tensor, x: Tensor, tau: float, p: dict[str, Tensor]) -> Tensor:
            f = b.rhs(s, x, tau, p)
            return f + _scatter(lib(s, x, tau, p, fi) @ W.T, lib.targets, d, f)

        return P, rk4_integrate(rhs, x, b.state_cols, b.dt, b.substeps, p)


def make_symbolic(base: Physics, library: Library | None) -> SymbolicPhysics:
    """`SymbolicODE` for an RHS library on an ODE prior, else `SymbolicPhysics`."""
    if library is not None and library.placement == "rhs":
        if not isinstance(base, ODEPhysics):
            raise TypeError("an RHS library needs an ODEPhysics prior")
        return SymbolicODE(base, library)
    return SymbolicPhysics(base, library)


def tangent(
    sp: SymbolicPhysics,
    x: Tensor,
    cols: Sequence[int] | np.ndarray,
    theta_names: Sequence[str] | None = None,
    raw: dict[str, Tensor] | None = None,
    xi: Tensor | None = None,
    library: Library | None = None,
) -> Tensor:
    """d M / d beta at (raw, xi), shape (n, d_out, q): beta is the raw values
    of `theta_names` (default the learnable parameters; log space for
    positive ones) followed by the flat entries `cols` of xi. Forward-mode
    derivatives, one JVP per column (`torch.func.jacfwd`)."""
    names = list(sp.learnable_names() if theta_names is None else theta_names)
    lib = library if library is not None else sp.library
    nt, nf = (lib.n_targets, lib.n_features) if lib is not None else (0, 0)
    dt = x.dtype
    raw0 = {n: (raw[n] if raw and n in raw else sp.base.raw[n].detach()).to(dt) for n in names}
    xi0 = (sp.xi * sp.mask).detach().to(dt) if xi is None else xi.to(dt)
    cols_t = torch.as_tensor(list(cols), dtype=torch.long)
    beta0 = torch.cat(
        [torch.stack([raw0[n] for n in names]) if names else x.new_zeros(0), xi0.reshape(-1)[cols_t]]
    )
    q = beta0.numel()
    if q == 0:
        return x.new_zeros(x.shape[0], sp.evaluate(x).shape[1], 0)
    k = len(names)
    use_lib = lib is not None and nf > 0
    if use_lib:
        used = set((np.asarray(list(cols), int) % nf).tolist()) | set(
            np.flatnonzero(xi0.numpy().any(0)).tolist()
        )
        fi = sorted(used)

    def g(beta: Tensor) -> Tensor:
        r = {n: beta[i] for i, n in enumerate(names)}
        if use_lib:
            flat = xi0.reshape(-1).index_put((cols_t,), beta[k:]) if len(cols_t) else xi0.reshape(-1)
            return sp.evaluate(x, raw=r, xi=flat.reshape(nt, nf), library=lib, feats=fi)
        return sp.evaluate(x, raw=r)

    return torch.func.jacfwd(g)(beta0)


# --------------------------------------------------------- linear algebra
def project_out(T: np.ndarray, rtol: float = 1e-8) -> np.ndarray:
    """Orthonormal basis U of the numerical column space of T: SVD, keep
    singular values above rtol * s_max * max(T.shape). Returns (N, rank)."""
    if T.size == 0 or T.shape[1] == 0:
        return np.zeros((T.shape[0], 0))
    U, s, _ = np.linalg.svd(T, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return np.zeros((T.shape[0], 0))
    keep = s > rtol * s[0] * max(T.shape)
    return U[:, keep]


def cluster_t(X: np.ndarray, y: np.ndarray, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients of `y` on `X` and their t-statistics with CR1
    cluster-robust variance; rows stacked over outputs carry their sample's
    unit. Returns (coef, t)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    uniq, inv = np.unique(units, return_inverse=True)
    G = len(uniq)
    scores = np.zeros((G, k))
    np.add.at(scores, inv, X * e[:, None])
    meat = scores.T @ scores
    c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = c * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 1e-300))
    return b, b / se


def _stlsq(X: np.ndarray, y: np.ndarray, tau: float, ridge: float, max_iter: int = 20) -> np.ndarray:
    """Sequentially thresholded ridge regression (pysindy.STLSQ when installed)."""
    try:
        from pysindy import STLSQ

        opt = STLSQ(threshold=tau, alpha=ridge, max_iter=max_iter, normalize_columns=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt.fit(X, y[:, None])
        return np.asarray(opt.coef_[0], float)
    except ImportError:
        return _stlsq_numpy(X, y, tau, ridge, max_iter)


def _ridge(X: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    return np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)


def _stlsq_numpy(X: np.ndarray, y: np.ndarray, tau: float, ridge: float, max_iter: int = 20) -> np.ndarray:
    """NumPy STLSQ with the semantics of pysindy.STLSQ (sum-of-squares ridge)."""
    p = X.shape[1]
    w = np.zeros(p)
    big = np.ones(p, bool)
    for _ in range(max_iter):
        if not big.any():
            break
        w = np.zeros(p)
        w[big] = _ridge(X[:, big], y, ridge)
        new = np.abs(w) >= tau
        if np.array_equal(new, big):
            break
        big = new
    w[~big] = 0.0
    if big.any():
        w[big] = _ridge(X[:, big], y, ridge)
    return w


@dataclass
class StepResult:
    """One linearised discovery step. `coef` and `active` cover all library
    entries passed in; `dtheta` is the least squares parameter update."""

    active: np.ndarray
    coef: np.ndarray
    dtheta: np.ndarray
    aliased: np.ndarray
    rank_T: int
    cond: float


def t_critical(n_units: int) -> float:
    """max(3, t_{0.9995}(C - 1)) for C units."""
    return max(3.0, float(stats.t.ppf(0.9995, max(n_units - 1, 1))))


def stlsq_step(
    T: np.ndarray,
    Psi: np.ndarray,
    r: np.ndarray,
    units: np.ndarray,
    tau: float,
    ridge: float,
    alias_tol: float = 1e-3,
    rtol: float = 1e-8,
    candidates: np.ndarray | None = None,
    screen: bool = True,
) -> StepResult:
    """Project the parameter tangent `T` out of `Psi` and `r`, drop aliased
    columns, threshold on unit-RMS columns, screen by cluster-robust t, and
    return unscaled coefficients and the parameter update (T4.1)."""
    p = Psi.shape[1]
    cand = np.ones(p, bool) if candidates is None else candidates.copy()
    U = project_out(T, rtol)
    r_p = r - U @ (U.T @ r)
    Psi_p = Psi - U @ (U.T @ Psi)
    raw_n = np.linalg.norm(Psi, axis=0)
    proj_n = np.linalg.norm(Psi_p, axis=0)
    aliased = (proj_n < alias_tol * raw_n) | (raw_n == 0)
    kept = cand & ~aliased
    coef = np.zeros(p)
    active = np.zeros(p, bool)
    cond = float("nan")
    if kept.any():
        idx = np.flatnonzero(kept)
        scale = np.sqrt(np.mean(Psi_p[:, idx] ** 2, axis=0))
        Xs = Psi_p[:, idx] / scale
        w = _stlsq(Xs, r_p, tau, ridge)
        act = np.abs(w) > 0
        n_units = len(np.unique(units))
        if screen and n_units >= 2:
            t_crit = t_critical(n_units)
            while act.any():
                b, t = cluster_t(Xs[:, act], r_p, units)
                at = np.abs(t)
                if at.min() >= t_crit:
                    w = np.zeros(len(idx))
                    w[act] = b
                    break
                # backward elimination: drop the weakest term, refit
                act[np.flatnonzero(act)[int(np.argmin(at))]] = False
            if not act.any():
                w = np.zeros(len(idx))
        w[~act] = 0.0
        coef[idx] = w / scale
        active[idx] = act
        if act.any():
            cond = float(np.linalg.cond(Xs[:, act]))
    resid = r - Psi @ coef
    if T.shape[1]:
        dtheta = np.linalg.lstsq(T, resid, rcond=None)[0]
    else:
        dtheta = np.zeros(0)
    return StepResult(active, coef, dtheta, aliased, U.shape[1], cond)


# ------------------------------------------------------------ the problem
class _Problem:
    """Stage-A least squares problem on fixed rows: residuals (y - M) / y_sd
    over the learnable raw parameters and the allowed library entries."""

    def __init__(
        self,
        sp: SymbolicPhysics,
        x: np.ndarray,
        y: np.ndarray,
        units: np.ndarray,
        y_sd: np.ndarray,
        library: Library | None,
    ):
        self.sp = sp
        self.X = torch.as_tensor(np.asarray(x, float), dtype=F64)
        self.y = np.asarray(y, float)
        self.d = self.y.shape[1]
        self.units = np.asarray(units)
        self.units_flat = np.repeat(self.units, self.d)
        self.y_sd = np.asarray(y_sd, float)
        self.library = library
        self.names = sp.learnable_names()
        self.qt = len(self.names)
        self.theta0 = np.array([sp.theta_init[n] for n in self.names], float)
        if library is None:
            self.nt, self.nf = 0, 0
            self.E = np.zeros(0, int)
        else:
            self.nt, self.nf = library.n_targets, library.n_features
            self.E = np.flatnonzero(library.allowed.ravel())
        # discovery paths of different thresholds often coincide; states
        # are cached so a shared path is computed once
        self._jac_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._pred_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()

    @staticmethod
    def _put(cache: OrderedDict, key: tuple, value: np.ndarray, size: int) -> None:
        cache[key] = value
        while len(cache) > size:
            cache.popitem(last=False)

    @property
    def nE(self) -> int:
        return len(self.E)

    def _raw(self, theta: np.ndarray) -> dict[str, Tensor]:
        return {n: torch.tensor(float(theta[i]), dtype=F64) for i, n in enumerate(self.names)}

    def _xi(self, xi: np.ndarray) -> Tensor:
        W = np.zeros(self.nt * self.nf)
        W[self.E] = xi
        return torch.as_tensor(W.reshape(self.nt, self.nf), dtype=F64)

    def predict(self, theta: np.ndarray, xi: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
        X = self.X if x is None else torch.as_tensor(np.asarray(x, float), dtype=F64)
        with torch.no_grad():
            if self.library is None or self.nf == 0:
                M = self.sp.evaluate(X, raw=self._raw(theta))
            else:
                W = self._xi(xi)
                fi = np.flatnonzero(W.numpy().any(0)).tolist()
                M = self.sp.evaluate(X, raw=self._raw(theta), xi=W, library=self.library, feats=fi)
        return M.numpy()

    def residual(self, theta: np.ndarray, xi: np.ndarray) -> np.ndarray:
        key = (theta.tobytes(), xi.tobytes())
        if key not in self._pred_cache:
            self._put(self._pred_cache, key, self.predict(theta, xi), 64)
        return (self.y - self._pred_cache[key]) / self.y_sd

    def mse(self, theta: np.ndarray, xi: np.ndarray, ridge: float = 0.0) -> float:
        r = self.residual(theta, xi)
        v = float(np.mean(r**2))
        if not np.isfinite(v):
            return float("inf")
        return v + ridge * float(np.sum(xi**2))

    def jac(self, theta: np.ndarray, xi: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """(n * d, qt + len(cols)) Jacobian of M / y_sd; `cols` index E."""
        key = (theta.tobytes(), xi.tobytes(), np.asarray(cols, int).tobytes())
        if key in self._jac_cache:
            self._jac_cache.move_to_end(key)
            return self._jac_cache[key]
        flat_cols = self.E[np.asarray(cols, int)] if len(cols) else np.zeros(0, int)
        lib = self.library if self.nf else None
        J = tangent(
            self.sp,
            self.X,
            flat_cols,
            self.names,
            raw=self._raw(theta),
            xi=self._xi(xi) if lib is not None else None,
            library=lib,
        )
        J = J.detach().numpy() / self.y_sd[None, :, None]
        J = J.reshape(-1, J.shape[-1])
        self._put(self._jac_cache, key, J, 8)
        return J


def fit_support(
    prob: _Problem,
    support: np.ndarray,
    cfg: ModelConfig,
    ridge: float = 0.0,
    theta_start: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Levenberg-Marquardt in (theta, xi[support]) from the prior's initial
    values; a step is accepted only if the training MSE decreases. Returns
    (theta, xi over E, MSE)."""
    theta = prob.theta0.copy() if theta_start is None else theta_start.copy()
    xi = np.zeros(prob.nE)
    support = np.asarray(support, int)
    q = prob.qt + len(support)
    cur = prob.mse(theta, xi, ridge)
    if q == 0:
        return theta, xi, cur
    lam = 1e-3
    for _ in range(cfg.lm_iters):
        J = prob.jac(theta, xi, support)
        r = prob.residual(theta, xi).ravel()
        n = len(r)
        A = J.T @ J / n
        g = J.T @ r / n
        if ridge:
            A[prob.qt :, prob.qt :] += ridge * np.eye(len(support))
            g[prob.qt :] -= ridge * xi[support]
        D = np.diag(A).copy() + 1e-12 * max(float(np.trace(A)), 1e-300)
        accepted = False
        while lam < 1e10:
            try:
                step = np.linalg.solve(A + lam * np.diag(D), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            th_new = theta + step[: prob.qt]
            xi_new = xi.copy()
            xi_new[support] += step[prob.qt :]
            m = prob.mse(th_new, xi_new, ridge)
            if m < cur:
                old = cur
                theta, xi, cur = th_new, xi_new, m
                lam = max(lam / 10, 1e-12)
                accepted = True
                break
            lam *= 10
        if not accepted or (old - cur) / max(old, 1e-300) < 1e-8:
            break
    return theta, xi, cur


def discover(prob: _Problem, tau: float, cfg: ModelConfig) -> tuple[np.ndarray, np.ndarray, float]:
    """Discovery at threshold `tau` from the prior's initial values and
    xi = 0. Returns (support as indices into E, aliased mask over E, final
    training MSE)."""
    theta = prob.theta0.copy()
    xi = np.zeros(prob.nE)
    cand = np.ones(prob.nE, bool)
    aliased = np.zeros(prob.nE, bool)
    cur = prob.mse(theta, xi)
    allcols = np.arange(prob.nE)
    prev: np.ndarray | None = None
    for _ in range(cfg.lib_rounds):
        J = prob.jac(theta, xi, allcols)
        T, Psi = J[:, : prob.qt], J[:, prob.qt :]
        r = prob.residual(theta, xi).ravel() + Psi @ xi
        st = stlsq_step(T, Psi, r, prob.units_flat, tau, cfg.lib_ridge, cfg.alias_tol, cfg.rank_rtol, cand)
        aliased |= st.aliased
        cand &= ~st.aliased
        accepted = False
        for j in range(6):
            s = 2.0**-j
            th_try = theta + s * st.dtheta
            xi_try = np.where(st.active, xi + s * (st.coef - xi), 0.0)
            m = prob.mse(th_try, xi_try)
            if m < cur:
                theta, xi, cur, accepted = th_try, xi_try, m, True
                break
        if not accepted:
            break
        act = xi != 0
        if prev is not None and np.array_equal(prev, act):
            break
        prev = act
    return np.flatnonzero(xi != 0), aliased, cur


def aliased_at_start(prob: _Problem, cfg: ModelConfig) -> np.ndarray:
    """Entries of E aliased with the parameter tangent at the start point."""
    if prob.nE == 0:
        return np.zeros(0, bool)
    J = prob.jac(prob.theta0, np.zeros(prob.nE), np.arange(prob.nE))
    T, Psi = J[:, : prob.qt], J[:, prob.qt :]
    U = project_out(T, cfg.rank_rtol)
    Pp = Psi - U @ (U.T @ Psi)
    rn = np.linalg.norm(Psi, axis=0)
    return (np.linalg.norm(Pp, axis=0) < cfg.alias_tol * rn) | (rn == 0)


def select_candidate(cands: Sequence[dict]) -> int:
    """One-SE rule over sets: the fewest terms among the candidates with
    cv_mse <= min cv_mse + its SE; ties by the lower cv_mse."""
    cv = np.array([c["cv_mse"] for c in cands], float)
    se = np.array([c["cv_se"] for c in cands], float)
    best = int(np.nanargmin(cv))
    thr = cv[best] + (se[best] if np.isfinite(se[best]) else 0.0)
    ok = [i for i in range(len(cands)) if cv[i] <= thr + 1e-15]
    return min(ok, key=lambda i: (cands[i]["n_terms"], cv[i]))


# ---------------------------------------------------------------- stage A
@dataclass
class IdentifyResult:
    """Outcome of stage A. `xi` is the full coefficient matrix, `mask` its
    active entries, `raw` the fitted raw parameter values."""

    support: tuple[str, ...]
    terms: dict[str, dict[str, float]]
    aliased: list[str]
    candidates: list[dict]
    theta: dict[str, float]
    n_units: int
    cond: float
    rank_T: int
    raw: dict[str, float] = field(default_factory=dict)
    xi: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    mask: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    library: Library | None = None
    train_mse: float = float("nan")

    def summary(self) -> dict:
        return {
            "support": list(self.support),
            "terms": self.terms,
            "aliased": self.aliased,
            "candidates": self.candidates,
            "theta": self.theta,
            "n_units": self.n_units,
            "cond": self.cond,
            "rank_T": self.rank_T,
        }


def _subset_units(rows: np.ndarray, units: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    """Whole units, drawn in a seeded order, until `max_rows` rows."""
    if len(rows) <= max_rows:
        return rows
    u = units[rows]
    uniq, counts = np.unique(u, return_counts=True)
    order = np.random.default_rng(40_000 + seed).permutation(len(uniq))
    keep: list = []
    total = 0
    for i in order:
        if total + counts[i] > max_rows and keep:
            break
        keep.append(uniq[i])
        total += counts[i]
    return rows[np.isin(u, keep)]


def make_folds(rows: np.ndarray, units: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    """Unit folds of `rows`: units shuffled with default_rng(20_000 + seed)
    and dealt into `n_folds` groups; leave-one-unit-out with fewer units."""
    uniq = np.unique(units[rows])
    perm = np.random.default_rng(20_000 + seed).permutation(uniq)
    k = min(n_folds, len(uniq))
    groups = [perm[i::k] for i in range(k)]
    return [rows[np.isin(units[rows], g)] for g in groups]


def _y_sd(y: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(y, float).std(0, ddof=1) if len(y) > 1 else np.ones(y.shape[1]), 1e-6)


def _problem(sp: SymbolicPhysics, x, y, units, rows, lib: Library | None) -> _Problem:
    lib_r = lib.with_stats(x[rows]) if lib is not None else None
    return _Problem(sp, x[rows], y[rows], units[rows], _y_sd(y[rows]), lib_r)


def identify_rows(
    sp: SymbolicPhysics,
    x: np.ndarray,
    y: np.ndarray,
    units: np.ndarray,
    rows: np.ndarray,
    folds: list[np.ndarray],
    cfg: ModelConfig,
    seed: int,
    library: Library | None,
) -> IdentifyResult:
    """Stage A on the training rows `rows` with unit folds `folds`. Nothing
    outside `rows` is used, so it can be rerun inside an outer fold."""
    lib = library
    if lib is not None and (lib.n_features == 0 or not lib.allowed.any()):
        lib = None
    n_units = len(np.unique(units[rows]))
    full = _problem(sp, x, y, units, rows, lib)
    cand_mode = cfg.lib
    if lib is None or cand_mode == "none" or n_units < cfg.lib_min_units:
        cand_mode = "none"
    flat = np.array(lib.flat_names()) if lib is not None else np.array([], str)
    E = full.E

    def names_of(supp: np.ndarray) -> tuple[str, ...]:
        return tuple(str(flat[E[i]]) for i in sorted(supp))

    candidates: list[dict] = []
    aliased = np.zeros(full.nE, bool)
    ridge = 0.0
    if cand_mode == "none":
        chosen = np.zeros(0, int)
        candidates.append(
            {"tau": None, "support": [], "n_terms": 0, "cv_mse": float("nan"), "cv_se": float("nan")}
        )
    else:
        sub = _subset_units(rows, units, cfg.lib_max_rows, seed)
        psub = _problem(sp, x, y, units, sub, lib)
        aliased = aliased_at_start(psub, cfg)
        if cand_mode == "dense":
            chosen = np.flatnonzero(~aliased)
            ridge = cfg.lib_ridge
            candidates.append(
                {
                    "tau": None,
                    "support": list(names_of(chosen)),
                    "n_terms": len(chosen),
                    "cv_mse": float("nan"),
                    "cv_se": float("nan"),
                }
            )
        else:
            taus = list(cfg.lib_taus)
            full_supp: list[np.ndarray] = []
            train_mse: list[float] = []
            for tau in taus:
                s, al, m = discover(psub, tau, cfg)
                aliased |= al
                full_supp.append(s)
                train_mse.append(m)
            # out-of-fold scores: discovery and fit rerun on each complement;
            # held-out errors are scaled by the complement's target sd
            n_c = len(taus) + 1
            unit_err: list[dict] = [{} for _ in range(n_c)]
            for f in folds:
                in_f = np.isin(sub, f)
                fit_rows = sub[~in_f]
                if len(np.unique(units[fit_rows])) < 2:
                    fit_rows = np.setdiff1d(rows, f)
                pf = _problem(sp, x, y, units, fit_rows, lib)
                score_sd = pf.y_sd
                supports = [discover(pf, tau, cfg)[0] for tau in taus] + [np.zeros(0, int)]
                fitted: dict[tuple[int, ...], np.ndarray] = {}
                for c, s in enumerate(supports):
                    key = tuple(int(i) for i in s)
                    if key not in fitted:
                        th, xi_, _ = fit_support(pf, s, cfg)
                        pred = pf.predict(th, xi_, x[f])
                        fitted[key] = np.mean(((y[f] - pred) / score_sd) ** 2, axis=1)
                    err = fitted[key]
                    for u in np.unique(units[f]):
                        unit_err[c][u] = float(err[units[f] == u].mean())
            for c in range(n_c):
                e = np.array(list(unit_err[c].values()), float)
                e = np.where(np.isfinite(e), e, np.inf)
                cv = float(e.mean()) if len(e) else float("inf")
                se = (
                    float(e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 and np.isfinite(cv) else float("nan")
                )
                supp = full_supp[c] if c < len(taus) else np.zeros(0, int)
                candidates.append(
                    {
                        "tau": taus[c] if c < len(taus) else None,
                        "support": list(names_of(supp)),
                        "n_terms": len(supp),
                        "cv_mse": cv,
                        "cv_se": se,
                        "train_mse": train_mse[c] if c < len(taus) else float("nan"),
                    }
                )
            sel = select_candidate(candidates)
            candidates[sel]["selected"] = True
            chosen = full_supp[sel] if sel < len(taus) else np.zeros(0, int)
    theta, xi_vec, mse = fit_support(full, chosen, cfg, ridge=ridge)
    # rank and conditioning of the final design
    rank_T, cond = 0, float("nan")
    if full.qt + len(chosen):
        J = full.jac(theta, xi_vec, chosen)
        T = J[:, : full.qt]
        rank_T = project_out(T, cfg.rank_rtol).shape[1] if full.qt else 0
        sc = np.sqrt(np.mean(J**2, axis=0))
        sc[sc == 0] = 1.0
        cond = float(np.linalg.cond(J / sc))
    W = np.zeros((full.nt, full.nf))
    mask = np.zeros((full.nt, full.nf), bool)
    if lib is not None:
        W.flat[E] = xi_vec
        mask.flat[E[chosen]] = True
        W[~mask] = 0.0
    terms: dict[str, dict[str, float]] = {}
    if lib is not None:
        for t, tn in enumerate(lib.target_names):
            for fi, fn in enumerate(lib.names):
                if mask[t, fi]:
                    terms.setdefault(tn, {})[fn] = float(W[t, fi])
    raw = {n: float(theta[i]) for i, n in enumerate(full.names)}
    with torch.no_grad():
        nat = sp.base_params({n: torch.tensor(v, dtype=F64) for n, v in raw.items()})
    return IdentifyResult(
        support=names_of(chosen),
        terms=terms,
        aliased=[str(flat[E[i]]) for i in np.flatnonzero(aliased)],
        candidates=candidates,
        theta={n: float(v) for n, v in nat.items()},
        n_units=n_units,
        cond=cond,
        rank_T=rank_T,
        raw=raw,
        xi=W,
        mask=mask,
        library=full.library,
        train_mse=mse,
    )


def identify(
    sp: SymbolicPhysics, data: Any, inner: Any, cfg: ModelConfig, seed: int, library: Library | None = None
) -> IdentifyResult:
    """Stage A on the training split of `data` with the folds of `inner`."""
    rows = data.splits["train"]
    units = data.meta["unit"].to_numpy()
    lib = sp.library if library is None else library
    return identify_rows(sp, data.x, data.y, units, rows, inner.folds, cfg, seed, lib)


def apply_result(sp: SymbolicPhysics, res: IdentifyResult) -> None:
    """Load a stage-A result into `sp`."""
    with torch.no_grad():
        for n, v in res.raw.items():
            sp.base.raw[n].fill_(v)
        if res.library is not None and res.xi.size:
            sp.library = res.library
            sp.xi.copy_(torch.as_tensor(res.xi, dtype=DTYPE))
            sp.mask.copy_(torch.as_tensor(res.mask))


# ---------------------------------------------------------------- recovery
def recovery(
    found: dict[str, float], true: dict[str, float], reference: dict[str, float]
) -> dict[str, float]:
    """Support and coefficient recovery over flat "target:feature" keys."""
    F, T = set(found), set(true)
    tp = len(F & T)
    prec = tp / len(F) if F else 1.0
    rec = tp / len(T) if T else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    if not T or not reference:
        err = float("nan")
    else:
        keys = sorted(F | set(reference))
        a = np.array([found.get(k, 0.0) for k in keys])
        b = np.array([reference.get(k, 0.0) for k in keys])
        err = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))
    return {
        "sym_precision": prec,
        "sym_recall": rec,
        "sym_f1": f1,
        "sym_exact": float(F == T),
        "sym_n_terms": float(len(F)),
        "sym_coef_err": err,
    }


def reference_coefficients(task: Task, library: Library | None = None) -> dict[str, float]:
    """Reference values of the true terms. Exact truths: `true_terms`. A
    truncated expansion (`real_gas`): least squares projection of the
    noise-free discrepancy true_map(x) - P(x) on the true-term columns, on
    the training rows."""
    true = flatten_terms(task.true_terms)
    if not true or not getattr(task, "truth_is_truncation", False):
        return true
    lib = library if library is not None else task.library()
    if lib is None:
        return true
    data = task.load()
    x = data.x[data.splits["train"]].astype(float)
    m = task.true_map(x)
    if m is None:
        return true
    phys = task.physics().double()
    X = torch.as_tensor(x, dtype=F64)
    with torch.no_grad():
        P = phys(X)
        Phi = lib.output_features(X, P, phys.params()).numpy()
    P = P.numpy()
    keys = list(true)
    out: dict[str, float] = {}
    for t, tn in enumerate(lib.target_names):
        ks = [k for k in keys if k.startswith(f"{tn}:")]
        if not ks:
            continue
        cols = [lib.names.index(k.split(":", 1)[1]) for k in ks]
        target = (m - P)[:, lib.targets[t]]
        coef = np.linalg.lstsq(Phi[:, cols], target, rcond=None)[0]
        out.update(dict(zip(ks, map(float, coef), strict=True)))
    return out

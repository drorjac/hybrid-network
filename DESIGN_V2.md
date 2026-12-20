# DESIGN_V2: symbolic residual hybrid and support-aware mixture

Implementation spec for two new families, `symres` and `mixture`, their
matched baselines, four new simulated tasks and the development and
confirmatory runs. Theory: `docs/theory_v2.md` (references of the form
T5.2). Protocol and analysis plan: `docs/protocol_v2.md` (P5 and so on).
Revision 2, after the independent review.

Hard constraints.

- The five existing families give bit-identical results. Every new hook
  defaults to a no-op. A golden test guards this (Section 11).
- The data of existing tasks at `data_seed = 0` do not change. A hash test
  guards this.
- Test and OOD rows are never used for fitting, selection, stacking or
  shrinkage.
- New results go to `results/v2_dev/` and `results/v2_confirm/`.
  `results/benchmark/` is read-only. Nobody opens `results/v2_confirm/`
  before the confirmatory run is complete (P1, P3).

## 0. File map

| file | status | content |
|---|---|---|
| `src/gatedphys/symbolic.py` | new | `Feature`, `Library`, builders, `SymbolicPhysics`, `SymbolicODE`, `tangent`, `project_out`, `stlsq_step`, `cluster_t`, `fit_support`, `identify`, `recovery`, `reference_coefficients` |
| `src/gatedphys/support.py` | new | `SupportKernel` |
| `src/gatedphys/inner.py` | new | `InnerSplits`: unit folds of the training units, stopping and calibration halves of the validation units |
| `src/gatedphys/sparse_hybrids.py` | new | `SymbolicResidualHybrid`, `PhysicsMixture` |
| `src/gatedphys/models.py` | edit | `FAMILIES`, `ModelConfig`, `Prediction`, `HybridModel` hooks, `make_model` |
| `src/gatedphys/training.py` | edit | hooks in `fit` and `_loss`, `build_model`, `evaluate` |
| `src/gatedphys/tasks/base.py` | edit | `data_seed`, `physics_branches`, `library`, `library_status`, `true_terms`, `true_map`, `get(name, **kw)` |
| `src/gatedphys/tasks/*.py` | edit | `data_seed` in every simulated `build`; branches and libraries |
| `src/gatedphys/tasks/pendulum.py` | edit | truth as class attributes; `pendulum_drag`, `pendulum_drag_inverse`, `pendulum_magnet` |
| `src/gatedphys/tasks/real_gas.py` | new | `real_gas` |
| `src/gatedphys/bench/runner.py` | edit | `variant_spec`, `Job.data_seed`, suites, columns, CSV migration, memory |
| `src/gatedphys/config.py`, `cli.py` | edit | `data_seeds`, suite names |
| `src/gatedphys/bench/v2_checks.py` | new | omitted-variable check, diagnostics |
| `src/gatedphys/bench/report_v2.py` | new | development report and the confirmatory analysis of P5 to P8 |
| `configs/v2_pilot.yaml`, `configs/v2_dev.yaml`, `configs/v2_confirm.yaml` | new | Section 10 |
| `tests/test_symbolic.py`, `test_support.py`, `test_inner.py`, `test_sparse_hybrids.py` | new | Section 11 |

## 1. Changes to the existing API

### 1.1 `models.py`

```python
FAMILIES = ("physics", "nn", "residual", "gated", "pinn", "symres", "mixture")

class Prediction(NamedTuple):
    y: Tensor
    physics: Tensor | None = None
    network: Tensor | None = None
    gate: Tensor | None = None
    symbolic: Tensor | None = None   # S(x), output units
    support: Tensor | None = None    # kappa(x), (n, 1)
    weights: Tensor | None = None    # pi(x), (n, K) or (n, K+1)
    experts: Tensor | None = None    # E_k(x), (n, d_out, K)
```

New `ModelConfig` fields. These defaults are frozen at `v2-freeze` (P3).

| field | default | meaning |
|---|---|---|
| `lib` | `"task"` | `"task"`, `"none"`, `"minus"` (task library without the task's `true_terms`), `"dense"` (task library, no threshold or test, ridge on all terms) |
| `lib_taus` | `(0.001, 0.002, 0.005, 0.01, 0.02, 0.05)` | STLSQ thresholds for discovery (unit-RMS columns, target-sd units) |
| `lib_ridge` | `1e-5` | STLSQ `alpha` |
| `lib_rounds` | `4` | discovery rounds per threshold |
| `lib_max_rows` | `6000` | training rows used in stage A (seeded subset, whole units) |
| `lib_min_units` | `5` | fewer training units: empty library |
| `lib_folds` | `5` | unit folds for candidate selection and out-of-fold stacking |
| `lm_iters` | `50` | Levenberg-Marquardt iterations per candidate fit |
| `rank_rtol` | `1e-8` | relative singular-value tolerance |
| `alias_tol` | `1e-3` | projected-to-raw norm ratio below which a column is aliased |
| `ortho_weight` | `10.0` | lambda_perp (T3.5); 0 disables |
| `support` | `True` | False sets kappa = 1 |
| `support_k`, `support_q`, `support_s`, `support_ref` | `10, 0.99, 0.5, 2048` | kernel (T3.3) |
| `shrink` | `True` | False sets alpha = 1 |
| `use_net` | `True` | False: no network (`symres:nonet`, `mixture:stack`) |
| `staged` | `True` | False: theta and active xi trainable in stage B, tangent refreshed every 10 epochs |
| `mix_gate` | `"support"` | `"support"`, `"local"` (kappa = 1 in pi and on the network), `"global"` (pi = w_bar) |
| `mix_convex` | `False` | network as a convex (K+1)-th branch |
| `mix_symbolic` | `True` | False: experts are the bare priors |

### 1.2 `HybridModel` hooks (all no-ops by default)

```python
class HybridModel(nn.Module):
    def prefit(self, task, data: TaskData, cfg: TrainConfig) -> TaskData | None:
        return None        # may return the TaskData used by the training loop
    def postfit(self, task, data: TaskData) -> None: ...
    def extra_loss(self, x: Tensor, out: Prediction, idx: np.ndarray) -> Tensor:
        return x.new_zeros(())
    @contextlib.contextmanager
    def rows(self, split: str, idx: np.ndarray | None = None):
        yield              # lets a model use cached per-row values
    def summary(self) -> dict: return {}
    def physical_parameters(self) -> dict[str, float]:
        return self.physics.physical_parameters()
```

`make_model(family, physics, d_in, d_out, cfg=None, branches=None, library=None)`.
For the new families it imports `sparse_hybrids` lazily. Both new classes
construct and run `forward` without a task and before `prefit` (empty
library, kappa = 1, alpha = 1, one expert), so the existing parametrised
shape test passes.

### 1.3 `training.py`

- `build_model`: for the new families pass `branches=task.physics_branches()`
  and `library=task.library()`.
- `fit`: after `set_scales`, `data_fit = model.prefit(task, data, cfg) or data`.
  The training loop uses `data_fit` (whose `"val"` split is the stopping
  half for the new families); `evaluate` uses the original `data`.
  Compute `params` after `prefit`. Wrap the training forward in
  `with model.rows("train", idx):` and the early-stopping prediction in
  `with model.rows("val"):`. After loading the best state call
  `model.postfit(task, data)`.
- `_loss(model, task, x, y, xc, idx)`: add `model.extra_loss(x, out, idx)`.
- `FitResult.extras = model.summary()`; `physical_parameters` from
  `model.physical_parameters()`.
- `evaluate`: add `support_mean` and `branch_weights` (JSON, keyed by
  `model.branch_names`) when present. For `mixture`, `gate = weights[:, :1]`
  (weight on the task's prior), so `gate_mean` keeps its meaning.

## 2. Inner splits (`inner.py`)

```python
@dataclass
class InnerSplits:
    folds: list[np.ndarray]     # lib_folds arrays of training-row indices, whole units
    stop: np.ndarray            # validation rows of the stopping half
    cal: np.ndarray             # validation rows of the calibration half
    @classmethod
    def make(cls, data: TaskData, n_folds: int, seed: int = 0) -> InnerSplits
```

- Folds: training units shuffled with `default_rng(20_000 + seed)` and
  dealt into `n_folds` groups. With fewer units than folds, leave-one-unit-out.
- Validation units split 50/50 by unit with `default_rng(30_000 + seed)`;
  stopping and calibration units are disjoint, with at least one unit in
  each; with one validation unit it is used for stopping, calibration is
  empty, alpha = 1 and the fit is flagged `alpha_fallback = 1`
  (amendment 1, A5).
- `seed` is the model seed, so matched variants with the same seed use the
  same inner splits.
- Test and OOD rows never enter `InnerSplits`.

The existing families keep early stopping on the whole validation split.
The new families stop on half of it, which can only disadvantage them in
the comparison.

## 3. `symbolic.py`

### 3.1 Library

```python
@dataclass(frozen=True)
class Feature:
    name: str
    fn: Callable[[Tensor, Tensor, float, dict[str, Tensor]], Tensor]  # (z, x, tau, p) -> (n,)

class Library:
    def __init__(self, features, placement: Literal["rhs", "output"], targets, target_names): ...
    names: list[str]
    def __call__(self, z, x, tau, p) -> Tensor          # (n, n_features)
    def flat_names(self) -> list[str]                    # "target:feature"
    def without(self, flat_names: set[str]) -> Library   # for lib="minus"
```

RHS placement: `z` is the RK4 state, `tau` the time within the step, `p`
the prior's parameters. Output placement: `z = x`, `tau = 0`.

`polynomial_features(cols, names, degree, source="z")` reads `powers_` and
`get_feature_names` from `pysindy.PolynomialLibrary(degree, include_bias=False)`
fitted on a dummy array (pysindy 2.1.0 on this machine gives
`x, v, x^2, x v, v^2, x^3, x^2 v, x v^2, v^3` for degree 3), and builds one
torch closure per power vector. `default_library(task, physics)`: output
placement, degree 2 over `task.library_cols` (default the first
`min(d_in, 6)` columns, standardised with training statistics), plus `P`
and `P^2`.

### 3.2 `SymbolicPhysics` and `SymbolicODE`

```python
class SymbolicPhysics(Physics):          # output placement: M = P + scatter(Phi(x) @ (xi*mask).T)
    base: Physics; library: Library | None
    xi: nn.Parameter                      # (n_targets, n_features), natural units
    mask: Tensor                          # bool buffer
    def forward(self, x) -> Tensor        # M(x)
    def parts(self, x) -> tuple[Tensor, Tensor]   # (P, S = M - P)
    def physical_parameters(self) -> dict[str, float]   # base only
    def terms(self) -> dict[str, dict[str, float]]

class SymbolicODE(SymbolicPhysics):      # rhs placement: rhs' = base.rhs + scatter(Phi(s,x,tau,p) @ (xi*mask).T)
```

Factor the RK4 loop of `ODEPhysics.forward` into a helper that takes an
rhs, and use it for both maps. The base is a registered submodule, so its
raw parameters and learnable flags are shared.

### 3.3 Tangent

`tangent(sp, x, cols) -> Tensor (n, d_out, q)`: derivative of `M(x)` with
respect to raw theta entries (log space for positive parameters) and flat
xi entries, one `torch.func.jvp` per column through
`torch.func.functional_call`. Stage A works in float64 NumPy on the
result.

### 3.4 Linear algebra

```python
def project_out(T: np.ndarray, rtol: float) -> np.ndarray
    """Orthonormal basis U of the numerical column space of T: SVD, keep
    singular values above rtol * s_max * max(T.shape). Returns (N, rank)."""

def cluster_t(X: np.ndarray, e: np.ndarray, units: np.ndarray) -> np.ndarray
    """t-statistics of the OLS coefficients of X with CR1 cluster-robust
    variance; rows stacked over outputs carry their sample's unit."""

def stlsq_step(T, Psi, r, units, tau, ridge, alias_tol, rtol) -> StepResult
```

`stlsq_step` (one linearised discovery step, T4.1):

1. `U = project_out(T)`; `r_p = r - U (U^T r)`; `Psi_p = Psi - U (U^T Psi)`.
2. Aliased: columns with `||Psi_p[:, j]|| < alias_tol * ||Psi[:, j]||`.
   They are attributed to the physical parameters and listed.
3. Scale kept columns to unit RMS.
4. `pysindy.STLSQ(threshold=tau, alpha=ridge, max_iter=20, normalize_columns=False)`.
5. Screening: drop active terms with `|t| < t_crit`,
   `t_crit = max(3, t_{0.9995}(C - 1))` with `C` the number of training
   units; refit; repeat until stable.
6. Return the new active set and coefficients, unscaled, and the least
   squares `dtheta` for them.

Report `rank(T)`, the condition number of the final active design and `C`.

### 3.5 Stage A

```python
@dataclass
class IdentifyResult:
    support: tuple[str, ...]; terms: dict; aliased: list[str]
    candidates: list[dict]          # support, n_terms, cv_mse, cv_se, train_mse
    theta: dict[str, float]; n_units: int; cond: float; rank_T: int

def fit_support(sp, support, x, y, y_sd, cfg) -> float          # LM fit, returns train MSE
def identify(sp, data, inner: InnerSplits, y_sd, cfg, seed) -> IdentifyResult
```

1. If the training split has fewer than `lib_min_units` units, or `lib ==
   "none"`: candidate set `{empty}`.
2. Discovery (`lib == "task"` or `"minus"`): for each `tau` in `lib_taus`,
   start from the prior's initial theta and xi = 0, all non-aliased terms
   active. For up to `lib_rounds` rounds: compute `r = (y - M)/y_sd`,
   `T`, `Psi`; `r_tilde = r + Psi xi`; `stlsq_step`; propose the joint
   update `(theta + dtheta, xi_new)`; accept the largest step
   `2^{-j}`, `j = 0..5`, that lowers the nonlinear training MSE; if none
   does, stop this `tau`. Record the final support.
3. Candidates: the distinct supports from step 2 plus the empty support.
   `lib == "dense"`: the single candidate "all non-aliased terms", ridge
   `lib_ridge`, no screening.
4. For each candidate, `fit_support` on all training rows: Levenberg-
   Marquardt in `(theta, xi_support)`, damping starting at 1e-3, a step is
   accepted only if the training MSE decreases (else the damping is
   multiplied by 10), stop at relative decrease below 1e-8 or `lm_iters`.
   The empty candidate is fitted the same way with theta alone.
5. Cross-validation: for each candidate and fold, `fit_support` on the
   other folds starting from the prior's initial parameters (never from
   the full-data fit), and the squared error on
   the fold's rows. Per unit, the mean squared error; `cv_mse` the mean over
   units, `cv_se` their sd over sqrt(units).
6. Select the candidate with the fewest terms among those with
   `cv_mse <= min cv_mse + cv_se`; ties by lower `cv_mse`. Candidates are
   compared as sets, so non-nested and non-monotone supports are handled.
7. Load the full-data fit of the selected candidate. If `staged`, freeze
   theta and xi.

Cost: discovery 6 thresholds x up to 4 rounds x (q + p) JVPs on at most
6000 rows; then (folds + 1) LM fits per candidate (typically 3 to 6
candidates). The pilot measures it per task (Section 10).

### 3.6 Recovery and reference coefficients

`recovery(found, true, reference) -> dict` over flat `target:feature` keys:
`sym_precision` (1 when nothing is found), `sym_recall` (1 when the truth
is empty), `sym_f1`, `sym_exact`, `sym_n_terms`, and
`sym_coef_err = ||xi_hat - xi_ref||_2 / ||xi_ref||_2` over the union of
supports (NaN for an empty truth).

`reference_coefficients(task, library)`: for tasks whose truth is exactly
in the library, `xi_ref = true_terms`. For `real_gas`, the truth is an
infinite expansion; `xi_ref` is the least squares projection of the
noise-free discrepancy `true_map(x) - P(x)` onto the columns of the three
listed terms on the training rows. The report gives both the error to
`xi_ref` and to the Taylor coefficients, and the RMS of the truncation
remainder.

## 4. `support.py`

```python
class SupportKernel(nn.Module):
    def __init__(self, k=10, q=0.99, s=0.5, n_ref=2048): ...
    def fit(self, xs_train: np.ndarray, seed: int) -> None
    def __call__(self, xs: np.ndarray) -> np.ndarray     # (n, 1)
```

- `fit`: keep at most `n_ref` standardised training rows (seeded);
  `sklearn.neighbors.NearestNeighbors(n_neighbors=k+1, n_jobs=1)`; radius
  `q`-quantile of the (k+1)-th neighbour distance of the reference rows
  (self excluded).
- `__call__`: `kneighbors(xs, k)` in chunks of 4096 rows; kappa from T3.3.
  Before `fit`, ones. Memory per chunk is bounded by sklearn's
  `working_memory` (set to 64 MB in the worker).
- Cache: in `prefit` the model computes kappa for its training rows, the
  stopping rows and the calibration rows once, and `rows(split, idx)`
  makes `forward` read the cache. Outside a `rows` context (test, OOD,
  user calls) kappa is computed on the fly. A test checks that cached and
  computed values agree.

## 5. `sparse_hybrids.py`

### 5.1 `SymbolicResidualHybrid` (family `symres`)

```python
def forward(self, x):
    P, S = self.physics.parts(x); M = P + S
    if not self.cfg.use_net: return Prediction(M, physics=P, symbolic=S)
    k = self._kappa(x)                       # cache inside rows(), else kernel; ones if not support
    z = torch.cat([self.xs(x), _clip_std(self.ys(M))], 1)
    corr = self.alpha * k * self.y_sd * self.net(z)     # net last layer zero-initialised
    return Prediction(M + corr, physics=P, network=corr, symbolic=S, support=k)
```

- `prefit`: `InnerSplits.make`; resolve the library; `identify`; fit the
  kernel on training inputs; cache kappa; compute the tangent buffer
  `A_train` `(n_train, d_out, q)` over all training rows (order of
  `data.part("train")`), divided by `y_sd`, its Gram matrix `G` and the
  pseudo-inverse `G_pinv` (tolerance `rank_rtol`). Return `data` with
  `splits["val"] = inner.stop`.
- `extra_loss(x, out, idx)`: `c = mean_i A_train[idx]^T g_i` with
  `g = out.network / y_sd`; return `ortho_weight * c^T G_pinv c`. Zero if
  `q == 0`, `ortho_weight == 0` or `use_net` is False. When `staged` is
  False, recompute `A_train`, `G` and `G_pinv` every 10 epochs.
- `postfit`: alpha on `inner.cal` (T3.4), computed with alpha = 1; 0 if
  the denominator is below 1e-12. Then the projection share
  `||Pi_A(kappa f)||^2 / ||kappa f||^2` on the training rows for the
  report.
- `summary`: support, terms, aliased, candidates, alpha, projection share,
  `n_units`, `cond`, `rank_T`.

### 5.2 `PhysicsMixture` (family `mixture`)

```
E = stack(expert_k(x))                         # (n, d_out, K)
k = kappa(x)                                   # ones if mix_gate == "local"
loc = softmax(gate(cat(xs(x), clip(ys(E_k)) for k)))
pi = k * loc + (1 - k) * w_bar                 # pi = w_bar if "global" or not use_net
Ebar = sum_k pi_k E_k
corr = alpha * k * y_sd * net(cat(xs(x), clip(ys(Ebar))))   # absent if not use_net
y = Ebar + corr
```

`mixture:stack` (`use_net=False, mix_gate="global"`) is `sum_k w_bar_k E_k`.
Convex variant: `f = unscale(net(xs(x)))`, `y = sum_k pi_k E_k + pi_{K+1} f`,
`w_bar[K] = 0`, no alpha.

- `prefit`: inner splits; `identify` per expert (`lib="none"` if
  `mix_symbolic` is False); freeze the experts. Out-of-fold predictions:
  for each fold, rerun the whole `identify` for each expert on the
  training units outside the fold (discovery, candidates, selection with
  inner folds from those units only, final fit from the prior's initial
  values), and predict the fold with that expert (amendment 1, A4). `w_bar` by
  `scipy.optimize.minimize(method="SLSQP")` on the simplex from the
  out-of-fold predictions of all training rows. With fewer than
  `lib_min_units` training units, `w_bar = e_prior`. Initialise the
  gate's last bias to `log(w_bar + 1e-3)`. Kernel and kappa cache. Return
  `data` with the stopping half as `"val"`.
- Learnable parameters shared between an expert and the library are
  handled by the aliasing rule: for `duffing`, the library column `x^3` is
  aliased with `beta` and is dropped for that expert.
- No projection penalty (the tangent of a gated mixture changes with the
  gate).
- `postfit`: alpha on `inner.cal`, comparator `sum_k pi_k E_k` (T5.7).
- `physical_parameters()`: `"<branch>.<param>"` for every expert, plus the
  unprefixed keys of the expert with the largest `w_bar` among those having
  the parameter.
- `summary`: `w_bar`, the condition number of the out-of-fold expert
  matrix, per-expert stage-A summaries, alpha. Recovery is scored on the
  expert with the largest `w_bar`.

## 6. Tasks

### 6.1 Base class

```python
class Task:
    true_terms: ClassVar[dict[str, dict[str, float]]] = {}
    library_status: ClassVar[str] = "generic"   # "oracle", "partial", "generic", "unseen"
    library_cols: ClassVar[tuple[int, ...] | None] = None
    def __init__(self, data_seed: int = 0): ...
    def physics_branches(self) -> dict[str, Physics]: return {"prior": self.physics()}
    def library(self) -> Library | None: return None
    def true_map(self, x: np.ndarray) -> np.ndarray | None: return None

def get(name: str, **kwargs) -> Task
```

At `data_seed = 0` every simulated task keeps its existing generation
(`default_rng(0)`, split seed 0), so the data are unchanged. For a non-zero
`data_seed`, the task builds
`ss = np.random.SeedSequence([zlib.crc32(name.encode()), data_seed])`,
`sim_ss, split_ss, model_ss = ss.spawn(3)`, draws the simulation from
`default_rng(sim_ss)` and the split from `default_rng(split_ss)`, and
exposes `model_seed = int(model_ss.generate_state(1)[0] % 2**31)`, which
the runner uses for every variant of the cell (amendment 1, A3). Real-data tasks raise
`ValueError` for a non-zero `data_seed`.

### 6.2 Branches

| task | `prior` | branch 2 | branch 3 |
|---|---|---|---|
| `pendulum`, `pendulum_drag`, `pendulum_drag_inverse`, `pendulum_magnet` | existing | `small_angle`: `sin(theta)` replaced by `theta` | `coulomb`: plus `-mu tanh(omega/0.1)` in the omega equation, `mu` learnable, positive, start 0.05 |
| `oscillator_inverse` | existing | `duffing` (oracle): plus `-beta x^3`, `beta` learnable, start 1.0 | `quadratic`: plus `-beta2 x abs(x)`, start 1.0 |
| `heat`, `heat_inverse`, `heat_exact` | existing | `one_mode`: `exp(-D pi^2 t) sin(pi x)` | `uniform_source`: prior plus `sum_{n=1,3,5,7} 4 s / (D n^3 pi^3) (1 - exp(-D n^2 pi^2 t)) sin(n pi x)`, `s` learnable, start 0 |
| `lotka_volterra` | existing | `logistic` (partial oracle, no season): `K` learnable, start 20 | `holling`: type II, `h` learnable, start 0.05 |
| `battery_sim` | existing | `linear_fade`: `Q - a_l s(T) H`, `a_l` start 1e-5 | `power_fade`: `Q - a s(T)((n+H)^z - n^z)`, `z` bounds (0.3, 1.0), start 0.5 |
| `rain_sensor`, CML | existing | `wet_antenna`: subtract learnable `A_w >= 0` (start 0.5 dB) from each attenuation sample before inversion | `linear`: alpha set to 1 |
| `nasa_battery` | existing | `linear_fade`: `Q - 10 lam_l` | `regeneration`: `Q exp(-10 lam) + r (1 - exp(-rest/24))`, `r` start 0.01 |
| `solar_surfrad` | existing | `smart_persistence`: `kt * a 1098 cosz exp(-b/cosz)`, `kt = x[:, 2]` | `kt_mean`: same with the mean of `x[:, 2:5]` |
| `real_gas` | ideal gas | `virial2`: plus `B rho^2`, `B` start 0 | `vdw` (oracle family): `rho R T/(1 - b rho) - a rho^2`, `a`, `b` start 0.2, 3e-5 |

### 6.3 Libraries and their status

| task | placement | library | status | true terms (`true_terms`) | removed by `lib="minus"` |
|---|---|---|---|---|---|
| `pendulum_drag` | rhs, target `omega` | `omega`, `omega^2`, `omega^3`, `omega|omega|`, `tanh(omega/0.1)`, `sin(theta)`, `cos(theta)`, `omega cos(theta)`, `sin(2 theta)`, `theta` | oracle | `omega|omega|`: -0.3 | `omega|omega|` |
| `pendulum_drag_inverse` | same | same (`omega` aliased with gamma) | oracle | same; `true_parameters = {"gamma": 0.1}` | `omega|omega|` |
| `pendulum` | same | same | partial (drag in the library; Coulomb `tanh(omega/0.05)` only approximated) | unscored | none |
| `pendulum_magnet` | same | same | unseen | unscored | none |
| `oscillator_inverse` | rhs, target `v` | degree-3 polynomial in `(x, v)` (`x`, `v` aliased) | oracle | `x^3`: -3.0 | `x^3` |
| `lotka_volterra` | rhs, targets `prey`, `predator` | `u, v, u^2, u v, v^2` times `1, cos, sin` of the advancing season phase | oracle | prey: `u sin` 0.2, `u^2` -1/30, `u^2 sin` -0.2/30 | the three prey terms |
| `heat`, `heat_inverse`, `heat_exact` | output | `g_j = sin(j pi x)(1 - exp(-D j^2 pi^2 (t - 0.3)_+))`, j = 1..12 | oracle (true switch-on time) | unscored | none |
| `real_gas` | output | `r, r^2, r^3, r^4, tau r, tau r^2, tau r^3, tau r^4, tau^2 r, tau^2 r^2` with `tau = T/300`, `r = rho/1000` | oracle (leading terms of the generating expansion) | truncation: `r^2` -0.3640, `tau r^2` 0.10643, `tau r^3` 0.004541 (scored against `xi_ref`, 3.6) | the three terms |
| `battery_sim` | output | degree-2 polynomial in `(n/1000, c, (T-25)/10, 1-Q)` | generic | unscored | none |
| `rain_sensor`, CML | output | `P`, `P^2`, `sqrt(P+1e-3)`, `Abar`, `Abar^2`, `Abar freq/100`, `Abar/(k L)`, `sd(window)` | generic | unscored | none |
| `nasa_battery` | output | `Q`, `Q rest/24`, `1-exp(-rest/24)`, `delta5`, `Q delta5`, `k/100`, `(k/100)^2` | generic | unscored | none |
| `solar_surfrad` | output | `P`, `P kt`, `P kt_15`, `P kt_30`, `cosz`, `cosz^2`, `kt`, `P rh/100`, `P temp/30` | generic | unscored | none |

`true_map(x)` is implemented for `oscillator_inverse`, the four pendulum
tasks (RK4 of the true field from the given state, 40 substeps),
`real_gas` (the vdW formula) and `heat_inverse` (lookup in the noise-free
solution; inputs lie on the solver grid).

## 7. New tasks

### 7.1 Pendulum variants (`tasks/pendulum.py`)

Refactor `Pendulum` so the truth is set by class attributes `c_d`, `mu`,
`m_mag` (0 for `pendulum`) and the prior by `learn_gamma`, `gamma0`. The
truth is

`theta'' = -4 sin(theta) - 0.1 theta' - c_d theta'|theta'| - mu tanh(theta'/0.05) - m_mag theta exp(-theta^2 / (2 * 0.3^2)) + A cos(1.5 t)`.

| task | `c_d` | `mu` | `m_mag` | prior gamma |
|---|---|---|---|---|
| `pendulum` (unchanged) | 0.3 | 0.03 | 0 | 0.1 known |
| `pendulum_drag` | 0.3 | 0 | 0 | 0.1 known |
| `pendulum_drag_inverse` | 0.3 | 0 | 0 | learnable, start 0.3, true 0.1 |
| `pendulum_magnet` | 0 | 0 | 2.0 | 0.1 known |

The magnet term is a restoring force localised near the bottom, which no
library feature or expert contains; near `theta = 0` it is close to
linear and can be partly absorbed by the `theta` and `sin(theta)`
features. Inputs, sampling, noise, splits, OOD (drive amplitude 1.3 to 2.0)
and regime labels as in `pendulum`; for `pendulum_magnet` the regime is
`"prior breaks"` where `|theta| < 0.6`.

### 7.2 `real_gas` (`tasks/real_gas.py`)

- Truth: `p = rho R T/(1 - b rho) - a rho^2` in MPa, CO2 constants
  `a = 0.3640 Pa m^6 mol^-2`, `b = 4.267e-5 m^3 mol^-1`, `R = 8.314462618`.
- Prior: `p = rho R T`, no learnable parameter.
- 80 isotherms, `T ~ U(320, 450)` K (above the vdW critical temperature,
  304 K, so isotherms are monotone); 40 densities per isotherm,
  `rho ~ U(50, 4000)` mol/m^3.
- Noise: `p_obs = p (1 + 0.003 e1) + 0.005 e2`.
- Input `(T, rho)`, target `p`, `unit` = isotherm. 20 of the 80
  isotherms are OOD isotherms (amendment 1, A6). OOD split: rows of OOD
  isotherms with `rho > 2500`. The other 60 isotherms give the
  train/val/test rows with `rho <= 2500`, split 70/15/15 by isotherm.
  Rows of OOD isotherms with `rho <= 2500` and rows of development
  isotherms with `rho > 2500` are not used. Estimand: density
  extrapolation on unseen isotherms.
- Regime: `"prior holds"` where `|p - rho R T|/p < 0.02`.
- The truncation remainder after the three listed terms is below 0.013 MPa
  for `rho <= 2500` and grows in the OOD range.
- PINN residual: `fn(x) - P(x)` at collocation rows with
  `T ~ U(320, 450)`, `rho ~ U(50, 200)`.
- 3200 rows generated: about 1040 train, 225 val, 225 test, 300 OOD used.

## 8. Runner

### 8.1 Variants

```python
SYMRES_OPTS = {
    "": {}, "nonet": {"use_net": False}, "nolib": {"lib": "none"},
    "minus": {"lib": "minus"}, "dense": {"lib": "dense"},
    "noortho": {"ortho_weight": 0.0}, "nosupport": {"support": False},
    "noshrink": {"shrink": False}, "joint": {"staged": False},
    "joint-noortho": {"staged": False, "ortho_weight": 0.0},
}
MIXTURE_OPTS = {
    "": {}, "stack": {"use_net": False, "mix_gate": "global"},
    "convex": {"mix_convex": True}, "local": {"mix_gate": "local"},
    "nosym": {"mix_symbolic": False},
}
```

`symres:minus` is called `symres:libminus` in the protocol; accept both
names.

### 8.2 Jobs and columns

- `Job` gets `data_seed: int = 0`; the key appends `|d<seed>` only when the
  seed is non-zero, so existing keys are unchanged. `run_job` calls
  `tasks.get(name, data_seed=job.data_seed)`; the task cache is keyed by
  `(name, data_seed)`.
- Append to `RUN_COLS`: `data_seed`, `support_mean`, `alpha`,
  `branch_weights`, `symbolic` (JSON of `res.extras`), `sym_precision`,
  `sym_recall`, `sym_f1`, `sym_exact`, `sym_coef_err`, `sym_n_terms`,
  `n_units`, `cond`, `max_rss_mb` (from `resource.getrusage`, converted
  for macOS and Linux).
- An existing `runs.csv` with fewer columns is rewritten once with the new
  columns before appending.
- The preds `.npz` of seed 0 also store `support`, `weights`, `experts`,
  `symbolic`.
- `run` orders jobs longest first by an expected cost (pilot medians per
  task and variant when present, else `results/benchmark` medians times 3
  for `symres` and 6 for `mixture`).

### 8.3 Suites

```python
NEW_TASKS = ("pendulum_drag", "pendulum_drag_inverse", "pendulum_magnet", "real_gas")
SIMULATED = (battery_sim, heat, heat_inverse, heat_exact, lotka_volterra, oscillator_inverse,
             pendulum, rain_sensor, *NEW_TASKS)               # 12
ORACLE = ("oscillator_inverse", "lotka_volterra", "pendulum_drag", "pendulum_drag_inverse", "real_gas")
DEV_MAIN = ("symres", "symres:nonet", "symres:nolib", "mixture", "mixture:stack", "mixture:convex")
ABL6 = ("pendulum_drag_inverse", "oscillator_inverse", "heat_exact", "real_gas", "rain_sensor", "nasa_battery")
CURVE8 = ("pendulum", "pendulum_drag", "oscillator_inverse", "heat", "heat_exact",
          "real_gas", "battery_sim", "nasa_battery")
CONFIRM = ("physics", "nn", "residual", "gated", "pinn@<w*>", "symres", "symres:nonet",
           "symres:nolib", "mixture", "mixture:stack")   # plus symres:libminus on ORACLE
```

| suite | content | seeds |
|---|---|---|
| `v2dev` (D1) | `DEV_MAIN` on all 16 tasks | model seeds 0-2, data seed 0 |
| `v2base` (D2) | existing `main` and `pinn` variants on `NEW_TASKS` | 0-2 |
| `v2abl` (D3) | `symres:{noortho, nosupport, noshrink, dense, libminus}` on `ABL6`; `symres:{joint, joint-noortho}` on `oscillator_inverse`, `pendulum_drag_inverse`, `heat_inverse`; `mixture:{local, nosym}` on `ABL6` | 0-2 |
| `v2curves` (D4) | `symres`, `mixture` on `CURVE8`; `physics`, `nn`, `residual`, `gated` on `NEW_TASKS`; fractions 0.05, 0.1, 0.25, 0.5 | 0-1 |
| `v2confirm` (C) | `CONFIRM` on `SIMULATED`, `symres:libminus` on `ORACLE` | model seed 0, data seeds 1001-1005 |

`BenchConfig` gets `data_seeds: list[int] = [0]`; `jobs_for` crosses them
with the model seeds for `v2confirm` only. The CLI accepts the five new
suite names.

## 9. Checks and report

`bench/v2_checks.py`:

- `ovb_table`: for `physics` on `oscillator_inverse` and `heat_inverse`,
  and `symres:libminus` on `ORACLE`, the bias predicted by Proposition 1:
  on the training rows, at the true parameters and the true terms of the
  selected support (zero for removed terms), `rho = true_map(x) - M(x)`,
  `a = [T, Psi_A]`, predicted `G_A^{-1} <a, rho>` mapped from raw to
  natural parameters to first order. Writes predicted and measured biases
  per dataset.
- `diagnostics`: kappa quantiles per split and by distance bin; projection
  share; term selection frequencies; `n_units`, `cond`, `rank_T`; the
  input-noise-to-feature variance ratio of each selected term on the ODE
  tasks; mixture weights on rows with kappa below 0.1 against `w_bar`.

`bench/report_v2.py`:

- Development report (`docs/results_v2_dev.md`): all D suites, per seed,
  labelled as development evidence, with the existing five families from
  `results/benchmark` for context, the recovery and ablation tables and the
  development hypotheses D1-D7 of the protocol.
- `--confirm`: the analysis of P5 to P8 exactly as written there, on
  `results/v2_confirm`, to `docs/results_v2_confirm.md`. The script is
  committed before the confirmatory run (P3) and tested on synthetic
  `runs.csv` files.

## 10. Cost, memory and the pilot

Medians from `results/benchmark/runs.csv` (seconds per fit): `residual`
5.4, `gated` 8.7, `nn` 4.8, PINN about 16; the whole existing benchmark
was 5.2 CPU-hours. The V2 numbers below are estimates, to be replaced by
the pilot's measurements: `symres` 60 s, `symres:nonet` 30 s,
`symres:nolib` 10 s, `mixture` 120 s, `mixture:stack` 80 s,
`mixture:convex` 120 s; curve fits at half these values.

| run | fits | CPU-hours (estimate) |
|---|---|---|
| D1 `v2dev` (6 x 16 x 3) | 288 | 5.6 |
| D2 `v2base` (8 x 4 x 3) | 96 | 0.3 |
| D3 `v2abl` (5 x 6 x 3 + 2 x 3 x 3 + 2 x 6 x 3) | 144 | 3.0 |
| D4 `v2curves` (2 x 8 x 4 x 2 + 4 x 4 x 4 x 2) | 256 | 1.9 |
| development total | 784 | 10.8 |
| C `v2confirm` (10 x 12 x 5 + 5 x 5) | 625 | 6.0 |

At 7 workers and about 80 % utilisation, the development run takes about
2 h and the confirmatory run about 65 min. Together this is about 3 h,
which exceeds the 2 h target for a single suite; the two runs are
separate and each fits in about 2 h. The confirmatory run is the one
that must not be cut.

Pilot (`configs/v2_pilot.yaml`): `symres`, `mixture`, `mixture:stack` and
`residual`, model seed 0, on `lotka_volterra` (largest library),
`oscillator_inverse` (RK4 with aliasing), `pendulum_magnet`, `real_gas`,
`heat_exact` and `cml_openmrg` (largest real dataset, 35 inputs), with 7
workers in parallel so that memory is measured under concurrency.
Recorded: seconds per fit split into stage A (discovery, candidate fits,
cross-validation), stage B and evaluation, and peak RSS per worker. The
pilot runs on development data only.

Cut rule, recorded here before the pilot:

1. If any worker's peak RSS exceeds 1.5 GB, lower `support_ref` to 1024
   and `lib_max_rows` to 3000, rerun the pilot.
2. If the projected development run exceeds 2 h: drop `mixture` from D4;
   then reduce D1 to model seeds 0-1; then reduce D3 to `oscillator_inverse`,
   `heat_exact`, `real_gas`.
3. If the projected confirmatory run exceeds 2 h: run it with 4 workers
   overnight; do not drop tasks, datasets or the variants of P4.
4. Any cut is recorded in the protocol's deviation log before the run.

## 11. Tests

`tests/test_symbolic.py`

- pysindy polynomial names for degree 3 match 3.1.
- `SymbolicODE` with xi = 0 equals the base `ODEPhysics`; with
  `xi[x^3] = -3` it matches `rk4_path` of the true oscillator to 1e-4.
- `tangent` matches central finite differences (float64, relative error
  below 1e-3).
- `project_out` on a rank-deficient `T` (a duplicated column) returns rank
  1 fewer than the number of columns and the same projection as on the
  deduplicated `T`.
- `stlsq_step`: `y = 2 t + 3 x^3 + noise`, `t = x + 0.1 u` unpenalised,
  library `{x^2, x^3, x^4}`: support `{x^3}`, coefficients within 2 %.
- Aliased detection: a library column equal to a physics column is listed
  in `aliased`.
- `cluster_t` is smaller in absolute value than the iid t-statistic when
  every cluster holds ten copies of one row.
- `fit_support` never increases the training MSE between accepted steps.
- Selection with non-nested candidates (sets {a, b}, {c}, {a, b, c}) whose
  cv errors are within one SE picks {c}.
- On pure noise, `identify` selects the empty support.
- Fewer than `lib_min_units` units: empty support.
- `recovery` edge cases; `reference_coefficients` for `real_gas` is within
  5 % of the Taylor values.

`tests/test_inner.py`

- Folds, stopping and calibration halves are disjoint, made of whole
  units, and contain no test or OOD row.
- Same seed, same splits; matched variants get the same splits.

`tests/test_support.py`

- At least 98 % of training rows have kappa = 1; kappa below 0.05 at three
  times the radius; monotone along a ray; ones before `fit`.
- Cached kappa inside `rows()` equals the on-the-fly value.

`tests/test_sparse_hybrids.py`

- `symres` equals `M` before stage B and when alpha = 0; inputs shifted by
  100 sd give `M` to 1e-6.
- `mixture` weights lie on the simplex and equal `w_bar` far away;
  `mixture:stack` equals `sum w_bar_k E_k`; `mixture:convex` equals
  `sum pi_k E_k + pi_{K+1} f`.
- The projection penalty is zero for a correction orthogonal to the
  tangent, positive for a tangent column, and unchanged when a tangent
  column is duplicated.
- `postfit` gives alpha = 0 for a network anti-correlated with the
  calibration residual, and uses only `inner.cal` rows (checked by
  poisoning the other rows).
- Out-of-fold stacking: an expert that memorises its training rows gets
  no advantage (its out-of-fold error is used).
- Stage A only: `pendulum_drag` support is `{omega|omega|}`;
  `real_gas` support equals the three listed terms; `mixture` on
  `real_gas` gives the largest `w_bar` to `vdw`. Marked `slow` if over
  20 s.

Existing tests

- `test_models.py`: the shape test covers the new families via `FAMILIES`.
- `test_tasks.py`: new tasks build; splits disjoint; `real_gas` OOD rows
  have `rho > 2500`; `true_terms` names exist in the library;
  `physics_branches()["prior"]` equals `physics()`; data hashes at
  `data_seed = 0` equal the values recorded before the change; a non-zero
  `data_seed` changes `x` and keeps the OOD rule.
- `test_training.py`: golden test, recorded before the change: test NRMSE
  of `residual`, `gated`, `pinn@0.1` on `pendulum`, seed 0,
  `TrainConfig(max_epochs=2)`, identical after it.
- `test_bench.py`: `variant_spec` for every new variant; `jobs_for` counts
  of Section 10 on a fixed task list; key format unchanged at
  `data_seed = 0`; CSV migration keeps all rows.

## 12. Ablations and matched baselines

| variant | removes | question |
|---|---|---|
| `symres:nonet` | the network | Is the network needed beyond prior plus sparse term? (P4 matched baseline) |
| `symres:nolib` | the library | Does the library add anything beyond support and shrinkage? (matched) |
| `mixture:stack` | gate and network | Does the local gate or the network add anything beyond global stacking? (matched) |
| `symres:libminus` | the true terms | How large is the parameter bias without them, and does it follow T5.1? |
| `symres:dense` | sparsity and selection | Does sparsity matter out of distribution? |
| `symres:nosupport` | the kernel | Is the kernel what keeps OOD error near the prior on `heat_exact` and `rain_sensor`? |
| `symres:noshrink` | alpha | Does shrinkage matter at low data? |
| `symres:noortho` | the penalty | Does it matter when parameters are frozen? |
| `symres:joint`, `joint-noortho` | staging | Does the penalty protect parameters when they move? Manipulation check: `joint-noortho` must show parameter drift for the comparison to be read. |
| `mixture:local` | kernel in the gate | Does the global fallback change OOD error? |
| `mixture:nosym` | expert corrections | Are the experts enough without S? |
| `mixture:convex` | residual network | The seed idea of a convex network branch |

## 13. Order of work

1. Record data hashes and golden training numbers.
2. Hooks in `models.py` and `training.py`; the full existing test suite.
3. `inner.py`, `symbolic.py`, `support.py` with tests.
4. `SymbolicResidualHybrid`; stage-A tests on `pendulum_drag` and
   `real_gas` (needs step 5 for the tasks).
5. `data_seed` in every simulated task; new tasks; libraries and
   branches.
6. `PhysicsMixture` with tests.
7. Runner, configs, CLI, `report_v2.py --confirm` on synthetic data.
8. Pilot; apply the cut rule; record deviations.
9. Development run; `v2_checks.py`; development report.
10. Freeze (`v2-freeze` tag), then the confirmatory run, then the
    confirmatory report, once.

Docstrings and generated docs follow the repository's writing rules.

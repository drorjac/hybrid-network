# Protocol for the evaluation of the V2 hybrids

Status: preregistration. This file is written and committed before any
result of the `symres` or `mixture` families exists. The theory is in
`docs/theory_v2.md`, the implementation in `DESIGN_V2.md`. Any change after
the commit is recorded in Section 10 with its date and reason, before the
confirmatory results are opened.

## 1. Evidence levels

- Development evidence. The existing `results/benchmark/` (one dataset per
  task, data seed 0, the fixed splits, five model seeds) was inspected
  before the V2 design was written. Its test and OOD splits, and every V2
  run on the same data, are development evidence. They are used to debug,
  to check mechanisms and to fix the settings listed in Section 4. They do
  not confirm any hypothesis.
- Confirmatory evidence. Every simulated task is regenerated with fresh
  data seeds (Section 2). These datasets are generated only by the
  confirmatory run, after the freeze in Section 3, and no one looks at
  them or at results on them before that run is complete. Only the
  hypotheses of Sections 5 and 6 are tested on them.
- Exploratory evidence. The real-data tasks (`cml_openmesh`,
  `cml_openmrg`, `nasa_battery`, `solar_surfrad`) cannot be regenerated.
  All results on them, the data-efficiency curves and the ablations are
  exploratory.

## 2. Confirmatory datasets

Tasks (12, all simulated): `battery_sim`, `heat`, `heat_inverse`,
`heat_exact`, `lotka_volterra`, `oscillator_inverse`, `pendulum`,
`rain_sensor`, `pendulum_drag`, `pendulum_drag_inverse`, `real_gas`,
`pendulum_magnet`.

Data seeds: 1001, 1002, 1003, 1004, 1005. The data seed sets every random
draw of the task's simulation (initial conditions, parameters drawn per
unit, noise, rain series) and the seed of its unit-level train/val/test
split. The OOD rule of each task (drive amplitude, temperature, time
window, frequency band, density) is unchanged. On the `heat` tasks the
sensor positions and the truth are deterministic, so a new data seed
changes the noise and the split. One model seed (0) is used per dataset,
so the five datasets are the replication unit.

## 3. Freeze

Before the confirmatory run:

1. All code, configs and defaults in `DESIGN_V2.md` Section 1.1 are fixed
   and tagged `v2-freeze` in git.
2. The analysis script (`report_v2.py --confirm`) is committed. It
   implements Sections 5 to 8 exactly and is run once on the confirmatory
   results.
3. The PINN weight per task is fixed: the weight with the lowest mean
   validation NRMSE in `results/benchmark` for existing tasks, and in the
   development run for the new tasks.
4. Any change to the settings after the development run is listed in
   Section 10.

## 4. Models in the confirmatory run

All with the defaults of `DESIGN_V2.md`, model seed 0.

| variant | role |
|---|---|
| `physics` | prior alone |
| `nn` | network alone |
| `residual` | existing best OOD family; comparator for PR1 and PR2 |
| `gated` | existing best ID family; comparator for PR3 |
| `pinn@w*` | PINN at the fixed weight |
| `symres` | new |
| `symres:nonet` | matched baseline: prior plus sparse symbolic term, no network |
| `symres:nolib` | matched baseline: residual with support kernel and shrinkage, no library |
| `symres:libminus` | misspecified library (true terms removed); only on tasks with an oracle library |
| `mixture` | new |
| `mixture:stack` | matched baseline: global stacking of the experts, no gate, no network |

All new variants and matched baselines use the same inner splits (folds,
stopping half and calibration half of the validation units) and the same
library and candidate search, so their tuning budgets are equal.

## 5. Primary outcomes

Metric: NRMSE as defined in the repository (RMSE over the task-wide target
sd), on the test split (in distribution) and the OOD split.

Effect. For variants $A$ and $B$, task $t$ and dataset $s$,
$d_{ts} = \log \mathrm{NRMSE}_A - \log \mathrm{NRMSE}_B$. Per task,
$\bar d_t$ is the mean over the five datasets and $v_t$ the sample
variance over them. The pooled effect gives each task equal weight:

$$
\Delta = \frac{1}{T}\sum_t \bar d_t, \qquad
\mathrm{SE}(\Delta) = \frac{1}{T}\Big(\sum_t \frac{v_t}{5}\Big)^{1/2},
$$

with Welch-Satterthwaite degrees of freedom. Inference is conditional on
the 12 tasks. $\exp(\Delta)$ is the geometric mean ratio of NRMSE.

Hypotheses (one-sided):

| id | null hypothesis | split | comparison |
|---|---|---|---|
| PR1 | $\Delta \ge \log 1.10$ | OOD | `symres` against `residual` (non-inferiority, margin 10 %) |
| PR2 | $\Delta \ge \log 1.10$ | test | `symres` against `residual` (non-inferiority, margin 10 %) |
| PR3 | $\Delta \ge 0$ | OOD | `mixture` against `gated` (superiority) |

Multiplicity. Holm's procedure over PR1 to PR3 at a family-wise one-sided
level of 0.025. If PR1 is rejected, the superiority hypothesis PR1s
($\Delta \ge 0$, OOD, `symres` against `residual`) is tested at the level
at which PR1 was rejected (gatekeeping).

The margin of 10 % is the largest loss of accuracy that would still make a
model with interpretable terms and a fallback to the prior worth using in
place of the residual hybrid. It was set without V2 results.

Task-level reporting. For every primary comparison, the per-task ratio
$\exp(\bar d_t)$ with its 95 % interval is reported, together with the
worst task. A task whose upper 95 % bound exceeds 1.25 is reported as a
task-level failure next to the pooled result, whatever the pooled result.

Sensitivity analyses (reported, not tested): random-effects pooling over
tasks (t-interval on the 12 values $\bar d_t$ with 11 degrees of freedom);
pooling without `heat_exact`; per-dataset tables.

## 6. Secondary outcomes

Reported with 95 % intervals over the five datasets. Holm over S1b, S3 and
S4 at one-sided 0.025; the rest are estimates without a test.

- S1, recovery on oracle-library tasks (`oscillator_inverse`,
  `lotka_volterra`, `pendulum_drag`, `pendulum_drag_inverse`, `real_gas`).
  S1a: support F1 against `true_terms`, coefficient error against the
  reference projection (`DESIGN_V2.md` 6.3), per task. S1b: absolute error
  of the physical parameters (zeta and omega on `oscillator_inverse`,
  gamma on `pendulum_drag_inverse`), `symres` against `residual`, paired
  over datasets; null: `symres` error not smaller. Manipulation check: on
  `pendulum_drag_inverse` the `residual` gamma error is reported first; if
  its 95 % interval includes errors below 10 %, the task is reported as not
  diagnostic for absorption, and S1b for gamma is not interpreted.
  `symres:nonet` is reported next to `symres` for every S1 quantity.
- S2, misspecified library (`symres:libminus`). Absolute difference
  between the measured parameter bias and the bias predicted by
  Proposition 1 from the truth (`v2_checks.py`), with interval; and the
  OOD NRMSE ratio against `residual`.
- S3, unseen mechanism (`pendulum_magnet`). Non-inferiority of `symres`
  against `residual` on the OOD split, margin 10 %, five datasets.
- S4, exact prior (`heat_exact`). Equivalence of `symres` and `physics` on
  the OOD split, margins of plus or minus 10 % on the ratio (two one-sided
  tests).
- S5, matched baselines. Pooled ratios, test and OOD, of `symres` against
  `symres:nonet` and `symres:nolib`, and of `mixture` against
  `mixture:stack`. These estimate how much of any effect comes from the
  network, the library and the gate.
- S6, mechanism checks. Distribution of kappa per split and by distance
  bin; the projection share of the network after stage B; mixture weights
  on OOD rows with kappa below 0.1 against the stacking weights; selection
  frequency of each library term over datasets; number of training units,
  rank and condition number of the stage-A design.

## 7. Failures and missing values

- A fit that raises an error or returns non-finite predictions is rerun
  once with model seed 100. If it fails again, it is a failure.
- A failure is assigned, for that task, dataset and split, the largest
  NRMSE among all variants in Section 4 on that cell. The number of
  failures per variant is reported.
- If a variant fails on more than one dataset of a task, the task is
  removed from the pooled analysis for all variants, and a sensitivity
  analysis with the imputation above is reported.
- Ties in NRMSE need no rule: the analysis uses differences, not ranks.

## 8. Reporting

Per task, per dataset and per variant: test and OOD NRMSE, physical
parameters, active terms, the selected candidate and its cross-validated
error, alpha, stacking weights, number of training units, condition
number, run time and peak memory. All deviations from this protocol.
Development results (data seed 0) are reported in a separate section,
labelled as development evidence.

## 9. Development hypotheses

Evaluated on data seed 0 in the development run, labelled as development
evidence, and used only to find bugs and to decide whether the
confirmatory run is worth its cost. None of them changes the confirmatory
analysis.

- D1. On `heat_exact`, `symres` OOD NRMSE is within 10 % of the prior's.
- D2. On `oscillator_inverse`, `symres` selects `x^3`, and recovers zeta
  and omega within 15 % and 5 %.
- D3. On `pendulum_drag`, `symres` selects exactly `omega|omega|`.
- D4. On `rain_sensor`, `symres` OOD NRMSE is within 10 % of the prior's.
- D5. On `nasa_battery` at 5 % of the training units, `symres` test NRMSE
  is within 20 % of the prior's.
- D6. On `real_gas`, `mixture` puts most of the stacking weight on `vdw`.
- D7. Omitted-variable check: the bias of the physics-only fits on
  `oscillator_inverse` and `heat_inverse` agrees in sign with Proposition
  1 computed from the truth.

## 10. Deviations

None yet.

## Revision 2 of the theory and design (before this protocol was committed)

Changes made after the independent review, for the record:

- Propositions restated for a fixed active set and a fixed linear (or
  linearised, with remainder) problem; Proposition 2 replaced by a
  fixed-tangent result; growth and decay conditions made explicit;
  stacking with expert variance and covariance; the shrinkage guarantee
  limited to the calibration rows with the correct comparator.
- Selection, stacking and shrinkage moved to unit-level folds inside the
  training units and a split of the validation units; test and OOD are not
  used for any choice.
- Existing test and OOD splits declared development evidence; fresh data
  seeds for confirmation.
- Oracle libraries labelled; misspecified-library runs, an unseen
  mechanism task and matched baselines added; the gas expansion scored as
  a truncation.

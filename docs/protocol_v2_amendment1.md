# Amendment 1 to the V2 protocol

Date: 2026-12-20. Filed before any result of the `symres` or `mixture`
families exists, development or confirmatory. It amends
`docs/protocol_v2.md` (committed in 8ad95c7), which is not edited. Where
this amendment and the protocol differ, this amendment applies. Reason for
all items: a second independent review of the protocol and design.

## A1. Failures (replaces protocol Section 7, bullets 2 and 3)

- A fit that raises an error or returns non-finite predictions is rerun
  once with a different model seed (the derived seed of A3 plus 100). If
  the rerun also fails, the fit is a failure.
- A failed fit is assigned, for each split of that task and dataset,

  $$
  \mathrm{NRMSE}_{\text{fail}} = \max\big(2\,\mathrm{NRMSE}_{\text{physics}},\; 1.5\,\mathrm{NRMSE}_{\text{worst}}\big),
  $$

  where $\mathrm{NRMSE}_{\text{physics}}$ is the physics-only NRMSE on the
  same task, dataset and split, and $\mathrm{NRMSE}_{\text{worst}}$ is the
  largest NRMSE among the variants of protocol Section 4 that did not fail
  on that cell. If the physics-only fit itself failed, only the second
  term is used.
- For physical-parameter outcomes, a failed fit is assigned a relative
  parameter error of $\max(1,\; 1.5\,e_{\text{worst}})$, with
  $e_{\text{worst}}$ the largest relative error among the variants that did
  not fail on that cell.
- No task, dataset or variant is removed from any analysis because of
  failures. Every planned task stays in the pooled estimates.
- The failure rate of each variant (failed fits over planned fits, with a
  Clopper-Pearson 95 % interval) is reported next to every primary and
  secondary result.

The estimand of every primary and secondary outcome is therefore the
failure-penalised NRMSE (or relative parameter error) defined above.

## A2. Secondary testing family (replaces the Holm sentence of protocol Section 6)

The family has exactly five hypotheses. Each is tested on the five
confirmatory datasets of one task, with a paired one-sample t-test on the
per-dataset differences (4 degrees of freedom). Relative parameter error is
$|\hat\theta - \theta^\star|/\theta^\star$.

| id | task | difference per dataset | null hypothesis | p-value |
|---|---|---|---|---|
| S1b-zeta | `oscillator_inverse` | rel. error of zeta, `symres` minus `residual` | mean >= 0 | one-sided t |
| S1b-omega | `oscillator_inverse` | rel. error of omega, `symres` minus `residual` | mean >= 0 | one-sided t |
| S1b-gamma | `pendulum_drag_inverse` | rel. error of gamma, `symres` minus `residual` | mean >= 0 | one-sided t |
| S3 | `pendulum_magnet` | log OOD NRMSE, `symres` minus `residual` | mean >= log 1.10 | one-sided t |
| S4 | `heat_exact` | log OOD NRMSE, `symres` minus `physics` | mean <= -log 1.10 or mean >= log 1.10 | TOST |

For S4, $p_{\text{low}}$ tests the null mean $\le -\log 1.10$ against
mean $> -\log 1.10$, $p_{\text{high}}$ tests the null mean $\ge \log 1.10$
against mean $< \log 1.10$, both one-sided t-tests, and
$p_{S4} = \max(p_{\text{low}}, p_{\text{high}})$.

Holm's procedure is applied to these five p-values at a family-wise level
of 0.025. S1b-gamma stays in the family whatever the manipulation check
of protocol Section 6 shows; when the check fails, its result is reported
as not diagnostic for absorption. All other secondary quantities are
estimates with intervals and no test.

## A3. Independent data streams (adds to protocol Sections 2 and 5)

For every confirmatory dataset, the simulation and its unit-level split
draw from

```python
ss = np.random.SeedSequence([zlib.crc32(task_name.encode()), data_seed])
sim_ss, split_ss, model_ss = ss.spawn(3)
```

`sim_ss` seeds every random draw of the simulation, `split_ss` the
train/val/test split, and the model seed of every variant on that cell is
`int(model_ss.generate_state(1)[0] % 2**31)`. The streams of different
tasks, and of different datasets of one task, are therefore independent,
and all variants on one cell see the same data, splits and model seed
(pairing). This justifies treating the 12 per-task mean differences as
independent in the pooled standard error of protocol Section 5.
Development data (`data_seed = 0`) keep their existing generation, so the
existing data are unchanged; they are not part of the confirmatory
analysis.

Added sensitivity analysis: a bootstrap over datasets, resampling the five
datasets of each task independently with replacement (10,000 resamples),
giving a percentile interval for the pooled effect of each primary
comparison.

## A4. Out-of-fold expert predictions (amends the stacking procedure)

The stacking weights of `mixture` are fitted on out-of-fold predictions in
which a held-out unit has no influence on its own prediction. For each of
the $K_f$ unit folds and each expert, the whole stage A is rerun on the
training units outside the fold: discovery, the candidate set,
cross-validated selection (with inner folds formed only from those units),
and the final fit, starting from the prior's initial parameters and
$\xi = 0$. No preprocessing statistic, support, or initial value computed
from all training units is used. The fold's rows are then predicted by
that refitted expert.

In the cross-validation that selects a support (for `symres` and for each
expert), the fit on each fold's complement also starts from the prior's
initial parameters, not from the full-data fit.

This multiplies the stage-A cost of `mixture` by about $1 + K_f$. The pilot
measures it. If the projected confirmatory run exceeds the limit of the
design's cut rule, $K_f$ for stacking is reduced from 5 to 3, recorded in
the deviation log before the confirmatory run. No other change to the
confirmatory variants is allowed for cost reasons.

## A5. Stopping and calibration units

The stopping and calibration halves of the validation units are disjoint.
With two or more validation units they are formed as in the design (50/50
by unit, at least one unit in each). With one validation unit, that unit
is used for stopping, the calibration set is empty, $\hat\alpha$ is set to
1, and the fit is flagged (`alpha_fallback = 1` in `runs.csv`). The number
of flagged fits per variant and task is reported.

## A6. `real_gas` OOD split and estimand

The OOD split of `real_gas` holds out whole isotherms. Of the 80
isotherms, 20 are drawn (with the split stream of A3, or seed 0 for the
development data) as OOD isotherms. The OOD split is every row of an OOD
isotherm with $\rho > 2500$ mol/m³. Rows of OOD isotherms with
$\rho \le 2500$ are not used. The other 60 isotherms provide the
train/val/test rows with $\rho \le 2500$, split 70/15/15 by isotherm; their
rows with $\rho > 2500$ are not used. OOD isotherms are drawn from the same
temperature range, so the shift is in density only.

Estimand: density extrapolation on unseen isotherms. Results on
`real_gas` are labelled this way in every table.

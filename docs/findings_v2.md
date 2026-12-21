# V2 findings: sparse symbolic closures and mixtures of physics experts

This page summarises the second round of models. The theory is in [theory_v2.md](theory_v2.md), the preregistered protocol in [protocol_v2.md](protocol_v2.md) with [amendment 1](protocol_v2_amendment1.md), and every deviation in [design_v2_deviations.md](design_v2_deviations.md). The full tables are in [results_v2_confirm.md](results_v2_confirm.md) (confirmatory) and [results_v2_dev.md](results_v2_dev.md) (development).

## Models

`symres` adds a sparse term $S(x) = \Theta(x)\xi$ from a candidate library to the physics prior. For ODE tasks the term sits inside the vector field and is integrated with RK4, so its coefficients have the units of the equation. The support is chosen by STLSQ with unit-level cross-validation, after the physical parameters are partialled out. A network then corrects what remains, scaled by a nearest-neighbour support kernel $\kappa(x)$ that falls to zero away from the training inputs, and by a factor $\alpha$ fitted in closed form on calibration units that take no part in stopping.

`mixture` keeps several physics experts, each with its own sparse correction. Its weights are $\pi(x) = \kappa(x)\,\mathrm{softmax}(h(x)) + (1-\kappa(x))\,\bar w$, where $\bar w$ comes from out-of-fold stacking. Away from the training data the weights return to $\bar w$ and the network correction vanishes.

## Protocol

The protocol and its amendment were committed before any `symres` or `mixture` result existed (commits `8ad95c7` and `ac3aa7d`). The results of the first benchmark already existed, and the protocol treats them as development evidence. The code was tagged `v2-freeze` before the confirmatory run. The confirmatory run regenerates the twelve simulated tasks with data seeds 1001 to 1005, which the development work did not use. That gives 60 paired datasets per comparison and 625 fits, none of which failed. Comparisons are geometric-mean NRMSE ratios over datasets, with Holm correction across the three primary outcomes.

## Primary outcomes (confirmatory)

| id | comparison | split | ratio | 95 % CI | result |
|---|---|---|---|---|---|
| PR1 | `symres` / `residual` | OOD | 0.693 | [0.643, 0.746] | noninferior (margin 1.10), and superior |
| PR2 | `symres` / `residual` | test | 1.017 | [0.998, 1.037] | noninferior |
| PR3 | `mixture` / `gated` | OOD | 0.449 | [0.407, 0.495] | superior |

The random-effects sensitivity analysis gives 0.693 [0.455, 1.054] for PR1. That interval crosses 1, because the effect differs strongly between tasks.

## Where the gain comes from

The gain out of distribution is concentrated on tasks whose library contains the missing term, or a close match to it.

- **Oracle-library tasks.** On `oscillator_inverse`, `real_gas`, `pendulum_drag`, `pendulum_drag_inverse` and `lotka_volterra`, the library contains the true term by design. This uses knowledge of the simulated truth that a real application would not have.
  - **Recovery.** On `oscillator_inverse` and the two drag tasks, `symres` selects the true support in all 5 datasets, with coefficient errors of 0.02 % to 1.2 %. On `lotka_volterra` it is exact in 3 of 5 datasets; in the other 2 it misses one term (F1 0.8, coefficient error about 13 %). On `real_gas` the selected support has 3 to 6 terms and the mean F1 is 0.52. The reference there is a truncated expansion of the van der Waals equation, which has no exact finite support.
  - **Accuracy.** The OOD ratio against `residual` is 0.29 on the oscillator and 0.23 on `real_gas`. On `real_gas`, OOD means density extrapolation on unseen isotherms (amendment A6).
- **The heat library.** On `heat` and `heat_inverse`, the library uses the heater's known switch-on time (ratios 0.31 and 0.35). Without it, the term could not be represented.
- **The other five simulated tasks.** On `battery_sim`, `heat_exact`, `pendulum`, `pendulum_magnet` and `rain_sensor`, the geometric mean ratio is 1.15, so `symres` is worse than `residual` on average. Two of these tasks favour `symres` (`heat_exact` 0.98, `pendulum` 0.92). On `pendulum_magnet`, whose mechanism no library term represents, the ratio is 1.46 [1.34, 1.59]. The preregistered noninferiority test S3 on this task failed (p = 0.9996). On `rain_sensor` the ratio is 1.47 [0.60, 3.58].
- **In distribution.** PR2 holds pooled, but `symres` is worse than `residual` on the test split of `pendulum_magnet` (1.22 [1.12, 1.32]) and `rain_sensor` (1.26 [1.14, 1.38]).
- **A library with the true term removed.** The point estimates of `symres:libminus` against `residual` OOD exceed 1 on all five oracle tasks: 2.63 on the oscillator, 2.90 on `real_gas`, and 1.03 to 1.28 on the others. The interval on `pendulum_drag` includes 1 ([0.98, 1.08]). In these simulations, a sparse term fitted from a library without the missing term extrapolated worse than a network correction.
- **Matched baselines.** On average over the 60 datasets, `symres` has 0.90 times the test error of `symres:nonet` and 0.96 times its OOD error. Against `symres:nolib` the OOD ratio is 0.38. In these averages, the library carries most of the OOD gain and the network adds a small improvement.

## Identifiability (secondary, confirmatory)

On the two inverse tasks with an oracle library, the physical parameters are recovered:

| task | parameter | `symres` | `residual` | physics only |
|---|---|---|---|---|
| `oscillator_inverse` | damping ratio | 0.3 % | 135.6 % | 5.3 % |
| `oscillator_inverse` | natural frequency | < 0.1 % | 22.6 % | 6.6 % |
| `pendulum_drag_inverse` | drag coefficient | 1.1 % | 226.2 % | 399.4 % |

These are relative errors, means over 5 datasets. The omitted-variable formula of Proposition 1 predicts the bias of a fit with the true term removed. On the oscillator, the mean absolute difference between the predicted and measured shift in the natural frequency is 0.005 [0.004, 0.006] (results_v2_confirm.md, misspecified library). The preregistered equivalence test S4 found `symres` equivalent to the prior on `heat_exact`, where the prior is exact.

## The gate (PR3)

`mixture` has lower OOD error than `gated` on 11 of 12 tasks. On two of them (`battery_sim` and `pendulum_magnet`) the interval crosses 1. The exception is `rain_sensor` (ratio 1.34, interval [0.53, 3.37]). On `heat_exact`, where the prior is exact, `gated` reaches OOD NRMSE 0.230 against 0.046 for the prior, and `mixture` reaches 0.046. In this experiment `mixture` avoids the drift that the first benchmark found. The comparison changes several parts at once (the support kernel, the experts and their sparse corrections), so it does not isolate the kernel. The matched baseline points the same way: `mixture` against global stacking without a gate or network (`mixture:stack`) gives 0.985 [0.923, 1.052] OOD and 0.884 [0.878, 0.891] on test. The learned gate improves accuracy in distribution, and the OOD advantage over `gated` is compatible with coming from the stacked experts alone.

## Failed or unresolved

- `real_gas`: discovery selects supports of 3 to 6 terms from collinear candidates (confirmatory sizes 6, 3, 3, 3 and 5; mean F1 0.52). Prediction is good (OOD 0.017), recovery is not.
- `rain_sensor`: `symres` is worse than the prior OOD in development (check D4: ratio 1.57) and is unstable across confirmatory datasets.
- `mixture` is costly: stage A takes up to 4,800 s a fit on `lotka_volterra` in development. Stacking used 3 folds instead of 5 in the confirmatory run (amendment A4).
- The four real-data tasks were run in development only, and are exploratory.
- Other deviations (see the log): the confirmatory run used 7 workers instead of the 4 named in the cut rule, the development suites were cut by the preregistered rule, and the development checks D1, D4, D5 and D7 use substitute comparators.

## Reading these results

In these simulations, a sparse symbolic closure inside the prior helped out of distribution when the candidate library contained the missing term or a close match, and was worse than the plain residual hybrid on average when it did not. Several of the favourable libraries used knowledge of the simulated truth. The tasks are few, and library quality was not varied independently of the task, so this is an observed pattern that may not hold elsewhere. The library is a modelling assumption of the same kind as the prior. It should be reported, and tested with a misspecified version, as `symres:libminus` does here.

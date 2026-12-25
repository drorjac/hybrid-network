# Failure analysis

Numbers are from `results/benchmark` (five seeds at the full training set,
three seeds on the data-efficiency curves), the same runs as
[Results](results.md). NRMSE is RMSE over the sd of the task's target.
"Gate" is the mean weight the gated hybrid puts on the physics branch.

## Across tasks

- In distribution the gated hybrid has the best mean rank (1.92 of 5 over
  12 tasks), then the residual hybrid (2.25) and the network alone (2.75).
  Out of distribution the order changes: residual 1.75, gated 2.50, network
  3.25. The residual hybrid is best on 8 of the 12 OOD splits.
- Where the gate is wrong out of distribution, it is because it is a
  function of the inputs: on inputs outside the training range it drifts.
  The residual form keeps the prior as its base and only adds a correction,
  so it degrades towards the prior instead of towards an arbitrary blend.
- The gate does separate regimes on most simulated tasks: 0.83 against 0.15
  on `battery_sim` (prior holds against breaks), 0.97 against 0.40 on
  `heat`. It separates them weakly where the prior's error is small in
  both regimes (`pendulum` 0.26 against 0.20, `oscillator_inverse` 0.45 and
  0.44).
- The PINN weight chosen on the validation split was 0.01 on 8 of 12
  tasks, the smallest in the grid: on tasks whose prior is wrong somewhere,
  the residual mostly costs accuracy, and validation picks the weight that
  switches it off. With the weight that small the PINN is close to the
  network alone, and its mean rank (3.42 in distribution, 3.50 OOD) is
  behind both hybrids.
- Ablations ([Results](results.md#ablations)). In distribution, a fixed
  0.5 blend is worse than the learned gate on 11 of 12 tasks (ratio 0.99 to
  1.50). Out of distribution it is worse on only 7 of 12 (0.68 to 1.59):
  where the learned gate drifts, a constant blend can be the safer choice.
  Removing the auxiliary branch loss helped on average: it is better than
  the default on 6 of 12 tasks in distribution and on 9 of 12 out of
  distribution, and ranking the eight variants (physics, network, residual,
  and five gated variants) it has mean rank 3.00 against 3.33 for the
  default in distribution and 3.33 against 4.50 out of distribution. The
  default (`aux_weight = 0.1`) was not changed after seeing this, since that
  would tune it on the test splits; it is listed as an open decision.

## Per task

### `pendulum`

The prior misses drag, which grows with the square of the speed. The
residual hybrid is best in both regimes and both splits (OOD 0.010 against
0.017 gated and 0.020 for the network). The gated hybrid's OOD error is
larger and more variable over seeds (± 0.003) because the stronger drive
takes the inputs outside the range on which the gate was fitted. With 5 %
of the training trajectories the residual hybrid keeps 0.010, while the
gated hybrid rises to 0.021 and the network to 0.034.

### `heat` and `heat_inverse`

The prior has no heater. In distribution the hybrids are tied (0.050 and
0.051). In the extrapolation window (t ≥ 0.6) the residual hybrid is best
(0.149) but with a wide interval (± 0.054); the gated hybrid (0.219 ± 0.127)
and the network (0.245 ± 0.161) vary even more between seeds. The PINN is
worse than the network at every weight in the grid, and more so the larger
the weight (OOD 0.284 at 0.01, 0.373 at 10; network 0.245), because its
residual enforces pure diffusion where the heater is on.

When D is unknown (`heat_inverse`, true 0.1, start 0.05), the gated hybrid
recovers it best: 0.0979 ± 0.0005 (−2.1 %). The physics-only fit is biased
low (0.0881, −11.9 %) because it uses D to imitate the heater's heat, and
the residual hybrid is worse still (0.0795 ± 0.0095, −20.5 %): its
correction can absorb part of the decay, so D is not identified.

### `heat_exact` (control: exact prior)

With exact physics the prior alone is best and the PINN extrapolates
(OOD 0.049, weight 0.1, against 0.338 for the network). The gated hybrid
fails here: its gate is 0.85 in distribution but falls to 0.40 in the
extrapolation window, and its OOD error is 0.128 ± 0.068, almost three
times the prior's. The figure on the results page shows the gate decaying
with time after t = 0.6. On the data-efficiency curve, with one training
time block (5 % and 10 % both round to one unit) the gated hybrid's error
is 3.5 and the network's 8.9, against 0.048 for the prior: a gate trained
on so little data does not learn to trust a prior that is exact.

### `lotka_volterra`

The prior misses the carrying capacity and the seasons. All learned models
are close (0.030 to 0.031 in distribution, 0.031 to 0.033 OOD); the residual
hybrid is best by a small margin. The gate weighs the prior little in both
regimes (0.31 where the prior holds, 0.21 where it breaks), which matches
the prior's error: it is off by a factor of three even where the prey is
scarce, because of the seasonal term.

### `battery_sim`

The prior misses the knee. The gate follows the regime closely (0.83
before the knee, 0.15 after). In distribution the gated hybrid is best
(0.033); out of distribution, on unseen temperatures, the residual hybrid
is (0.034, against 0.036). The physics-only fit of the SEI rate is biased
upward by the knee (0.00510; the cells were drawn around 0.0045), while the
residual and gated hybrids give 0.00464 and 0.00466.

### `oscillator_inverse`

The task is the recovery of zeta = 0.08 and omega = 2.5 with an unmodelled
cubic spring. The PINN (zeta +1.1 %, omega +8.6 %), the gated hybrid
(+3.9 %, +7.2 %) and the physics-only fit (−4.8 %, +6.7 %) all overestimate
omega, because the stiffening spring raises the apparent frequency. The
residual hybrid does not move the parameters far from where they start
(0.192 and 1.93 from 0.2 and 1.8): its network fits the data and the
parameters are not identified. The residual hybrid is also the most
accurate predictor here (OOD 0.053). Accuracy and parameter recovery point
to different models.

### `rain_sensor` (simulated microwave links)

The prior is the inverse ITU power law; the simulation adds wet antennas,
drift, noise and quantisation. In training (15-40 GHz) the wet antenna
dominates in 48 % of the test bins and rain dominates in only 4 %, and the
prior alone has NRMSE 1.12. On the OOD links (50-80 GHz) k is larger, rain
dominates in 24 % of bins, and the prior is the best model (0.339). The
learned models do not transfer to the new band: the network reaches 0.552,
the gated hybrid 0.488 ± 0.168, the residual hybrid 0.355 ± 0.221. In dry
OOD bins the prior's error is 0.055 against 0.197 for the gated hybrid.

### `cml_openmesh` (real links, New York)

In distribution the gated hybrid is best (0.329). On the held-out links the
prior is best (0.462 against 0.505 gated and 0.525 for the network). The
regime breakdown runs against the labels: the prior does best in dry bins
(0.085 OOD, thanks to its dead zone), and in heavy rain, where the law is
expected to hold, every model has NRMSE above 1.2 and the prior is the
worst in distribution (2.01). The gate learned this: 0.71 in dry bins and
0.16 in heavy rain. On real links the reference (personal weather stations
and gauges up to 3 km away) and the 1-dB quantisation limit what any model
can do in heavy rain.

### `cml_openmrg` (real links, Gothenburg)

The prior alone is far off (3.72 in distribution, 12.7 in heavy rain),
consistent with the original CML study in `examples/cml_icassp`, which
found the same for ITU coefficients on this archive. The network, the gated
hybrid and the PINN tie (0.326 to 0.330 in distribution, 0.551 to 0.552
OOD). The residual hybrid is the worst learned model out of distribution
(0.999 ± 0.144): it starts from a prior that is wrong by a factor of ten
and its correction does not carry over to unseen links.

### `nasa_battery` (real cells)

The prior (exponential fade) has no rest effect. In distribution the gated
hybrid is best (0.088); on the held-out cell B0018 the residual hybrid is
(0.138, against 0.177 gated and 0.189 for the network). With little data
the hybrids are not safe: with 5 % of the training blocks the residual
hybrid's error is 2.46 and the gated hybrid's 1.27, against 0.175 for the
prior, and the prior stays best up to 10 %.

### `solar_surfrad` (real irradiance)

All learned models tie (0.604 to 0.608 in distribution, 0.312 to 0.319 OOD;
the OOD values are lower because winter irradiance is lower and NRMSE uses
the task-wide sd). The gate puts little weight on the clear-sky prior
(0.15 on clear hours, 0.08 under cloud). The prior is worse than the
network even on clear hours (0.622 against 0.538). Its two constants are
fitted on all hours, cloudy ones included, which pulls the clear-sky curve
down (a = 0.89 instead of the nominal 1); a prior fitted only on clear
hours, or a better clear-sky model with turbidity, would be a fairer test
of the gate on this task.

## What was not tested

- Architectures other than MLPs (no recurrent or convolutional networks
  over the CML windows, unlike the original study's GRU).
- Hyperparameters were not tuned per task; every model uses the same
  widths, learning rate and early stopping.
- The PINN weight grid stops at 0.01; smaller weights were not tried.
- The gate's inputs were not restricted to physically meaningful features,
  which might extrapolate better than raw inputs.

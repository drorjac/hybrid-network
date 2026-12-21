Under distribution shift, a residual hybrid (a physics prior plus a learned correction) is the most robust of five model families across 12 physics tasks (8 simulated, 4 on public data): mean rank 1.75, best on 8 of 12 out-of-distribution splits. A learned gate between the prior and a network is best in distribution (mean rank 1.92) and falls to 2.50 out of distribution, because the gate depends on the inputs and drifts outside the training range. On 3 of the 12 shifts the uncorrected physics beats every learned model.

# gatedphys: hybrid physics + ML models, and a benchmark of when they work

![NRMSE of five model families on twelve tasks, in distribution and out of distribution](docs/figures/leaderboard.png)

`gatedphys` puts five ways of combining a physics law with data behind one interface (physics only, network only, residual hybrid, gated hybrid, PINN), and scores them on tasks where the law holds in some regimes and fails in others. Every task has fixed splits, an out-of-distribution split, per-sample regime labels, and five seeds per result. The physical constants of the law can be learned, which turns any task into an inverse problem.

## Install

```bash
git clone https://github.com/drorjac/hybrid-network && cd hybrid-network
pip install -e ".[dev,data]"      # Python 3.11+, PyTorch (CPU is enough)
gatedphys download                # optional: NASA batteries and SURFRAD, about 300 MB
```

## Quick start

```python
import gatedphys as gp

task = gp.tasks.get("pendulum")                    # data, fixed splits, physics prior
model = gp.build_model("gated", task, seed=0)      # physics | nn | residual | gated | pinn
res = gp.fit(model, task, gp.TrainConfig(seed=0))
print(res.metrics["test"]["nrmse"], res.metrics["ood"]["nrmse"])
print(res.metrics["test"]["gate_mean"])            # mean weight on the physics branch

print(gp.compare("oscillator_inverse"))            # every family, 3 seeds, recovered constants
```

A new task is a class with `build()` and `physics()`; the [tutorial](docs/tutorial.md) adds one in 20 lines. The flagship notebook, [`notebooks/flagship.ipynb`](notebooks/flagship.ipynb), runs end to end on a laptop CPU. `examples/` has one script per task.

## Tasks

| task | data | what |
|---|---|---|
| `battery_sim` | simulated | Simulated capacity fade, 50 cycles ahead, with an unmodelled knee. |
| `cml_openmesh` | real | Rain from 10 OpenMesh (New York) links at 24-68 GHz, 15-min bins, gauge reference. |
| `cml_openmrg` | real | Rain from 37 OpenMRG (Gothenburg) links at 28-39 GHz, 10-min bins, gauge reference. |
| `heat` | simulated | 1-D heat equation from 16 noisy sensors, with an unmodelled heater from t = 0.3. |
| `heat_inverse` | simulated | The heat task with the diffusivity D unknown (starts at 0.05, true 0.1). |
| `heat_exact` | simulated | Control: the heat task without the heater, so the prior is exact. |
| `lotka_volterra` | simulated | Predator-prey one step of 0.5, with unmodelled carrying capacity and seasonal growth. |
| `nasa_battery` | real | NASA PCoE Li-ion cells: capacity ten cycles ahead, with capacity regeneration after rests. |
| `oscillator_inverse` | simulated | Recover zeta and omega of an oscillator with hidden cubic stiffness. |
| `pendulum` | simulated | Driven pendulum, one step of 0.25 s, with unmodelled drag and Coulomb friction. |
| `rain_sensor` | simulated | Rain from simulated microwave links: an ITU power law with wet antennas, drift and noise. |
| `solar_surfrad` | real | Measured solar irradiance one hour ahead at NOAA SURFRAD Boulder, clear-sky prior. |

Priors, failure regimes, OOD splits and sample counts: [docs/tasks.md](docs/tasks.md). Data sources, licenses and sizes are listed there too; nothing large is stored in the repository.

## Leaderboard

Test NRMSE (RMSE over the sd of the task's target), mean over 5 seeds ± half-width of the 95 % t-interval; bold is the lowest mean. The PINN uses, per task, the physics-loss weight with the lowest validation error.

Out of distribution:

| task | physics only | NN only | residual hybrid | gated hybrid | PINN |
|---|---|---|---|---|---|
| `battery_sim` | 0.104 ± 0.000 | 0.042 ± 0.003 | **0.034 ± 0.000** | 0.036 ± 0.002 | 0.042 ± 0.002 |
| `heat` | 0.442 ± 0.000 | 0.245 ± 0.161 | **0.149 ± 0.054** | 0.219 ± 0.127 | 0.284 ± 0.013 |
| `heat_inverse` | 0.334 ± 0.001 | 0.245 ± 0.161 | **0.117 ± 0.062** | 0.209 ± 0.121 | 0.240 ± 0.008 |
| `heat_exact` | **0.045 ± 0.000** | 0.338 ± 0.167 | 0.046 ± 0.001 | 0.128 ± 0.068 | 0.049 ± 0.003 |
| `lotka_volterra` | 0.126 ± 0.000 | 0.033 ± 0.001 | **0.031 ± 0.000** | 0.033 ± 0.001 | 0.033 ± 0.001 |
| `oscillator_inverse` | 0.150 ± 0.001 | 0.067 ± 0.006 | **0.053 ± 0.007** | 0.075 ± 0.010 | 0.073 ± 0.005 |
| `pendulum` | 0.107 ± 0.000 | 0.020 ± 0.003 | **0.010 ± 0.000** | 0.017 ± 0.003 | 0.022 ± 0.002 |
| `rain_sensor` | **0.339 ± 0.000** | 0.552 ± 0.120 | 0.355 ± 0.221 | 0.488 ± 0.168 | 0.567 ± 0.170 |
| `cml_openmesh` | **0.462 ± 0.000** | 0.525 ± 0.033 | 0.558 ± 0.080 | 0.505 ± 0.036 | 0.527 ± 0.049 |
| `cml_openmrg` | 3.518 ± 0.000 | 0.551 ± 0.013 | 0.999 ± 0.144 | 0.552 ± 0.015 | **0.551 ± 0.010** |
| `nasa_battery` | 0.236 ± 0.000 | 0.189 ± 0.036 | **0.138 ± 0.012** | 0.177 ± 0.008 | 0.186 ± 0.028 |
| `solar_surfrad` | 0.494 ± 0.001 | 0.316 ± 0.008 | **0.312 ± 0.011** | 0.313 ± 0.002 | 0.319 ± 0.013 |
| mean rank | 4.00 | 3.25 | 1.75 | 2.50 | 3.50 |

In distribution:

| task | physics only | NN only | residual hybrid | gated hybrid | PINN |
|---|---|---|---|---|---|
| `battery_sim` | 0.086 ± 0.000 | 0.037 ± 0.001 | 0.034 ± 0.000 | **0.033 ± 0.001** | 0.036 ± 0.001 |
| `heat` | 0.131 ± 0.000 | 0.058 ± 0.003 | **0.050 ± 0.001** | 0.051 ± 0.001 | 0.060 ± 0.004 |
| `heat_inverse` | 0.115 ± 0.000 | 0.058 ± 0.003 | 0.052 ± 0.002 | **0.052 ± 0.001** | 0.062 ± 0.004 |
| `heat_exact` | **0.048 ± 0.000** | 0.060 ± 0.018 | 0.049 ± 0.000 | 0.049 ± 0.001 | 0.052 ± 0.002 |
| `lotka_volterra` | 0.112 ± 0.000 | 0.031 ± 0.000 | **0.030 ± 0.000** | 0.031 ± 0.000 | 0.031 ± 0.000 |
| `oscillator_inverse` | 0.031 ± 0.000 | 0.015 ± 0.000 | **0.015 ± 0.000** | 0.016 ± 0.001 | 0.016 ± 0.000 |
| `pendulum` | 0.046 ± 0.000 | 0.010 ± 0.000 | **0.009 ± 0.000** | 0.010 ± 0.000 | 0.010 ± 0.000 |
| `rain_sensor` | 1.117 ± 0.000 | 0.212 ± 0.025 | 0.210 ± 0.030 | **0.194 ± 0.012** | 0.207 ± 0.023 |
| `cml_openmesh` | 0.475 ± 0.000 | 0.337 ± 0.016 | 0.352 ± 0.008 | **0.329 ± 0.011** | 0.345 ± 0.011 |
| `cml_openmrg` | 3.721 ± 0.000 | 0.327 ± 0.023 | 0.378 ± 0.018 | **0.326 ± 0.023** | 0.330 ± 0.020 |
| `nasa_battery` | 0.174 ± 0.000 | 0.094 ± 0.008 | 0.106 ± 0.016 | **0.088 ± 0.002** | 0.096 ± 0.010 |
| `solar_surfrad` | 0.826 ± 0.000 | **0.604 ± 0.002** | 0.604 ± 0.002 | 0.606 ± 0.005 | 0.608 ± 0.002 |
| mean rank | 4.67 | 2.75 | 2.25 | 1.92 | 3.42 |

Per-task figures (error by regime, the gate over time, data efficiency), the gate and PINN-weight ablations and parameter recovery: [docs/results.md](docs/results.md). What fails and why, task by task: [docs/analysis.md](docs/analysis.md). Some findings:

- The gate tracks the regime where the prior's error differs strongly between regimes (weight on physics 0.83 before the battery knee, 0.15 after it), but it is a function of the inputs, and out of the training range it drifts: on the heat equation with exact physics its weight on the prior falls from 0.85 to 0.40 in the extrapolation window, and its error is almost three times the prior's.
- PINNs extrapolate when the physics is exact (heat equation, OOD NRMSE 0.049 against 0.338 for the network) and get worse with weight when it is not (with an unmodelled heater, 0.284 at weight 0.01 and 0.373 at 10, against 0.245 for the network).
- Accuracy and identifiability disagree: on the oscillator the residual hybrid predicts best but leaves the damping ratio 140 % off; the PINN and the gated hybrid recover it within 4 %.
- With 5 % of the training data, every hybrid on the NASA batteries is worse than the physics prior alone (NRMSE 1.27 to 2.46 against 0.175).

## V2 (experimental): sparse symbolic closures and expert mixtures

Two further families, `symres` and `mixture`, add a sparse term from a candidate library inside the physics prior, chosen by cross-validated sparse regression, and a network correction that fades out away from the training data. They were tested under a preregistered protocol on the twelve simulated tasks regenerated with fresh data seeds (60 paired datasets per comparison). Out of distribution, `symres` has 0.69 [0.64, 0.75] times the error of the residual hybrid, and `mixture` 0.45 [0.41, 0.49] times that of the gated hybrid. The gain is concentrated on tasks whose library contains the missing term, several of them by construction. With that term removed from the library, or on a mechanism the library cannot express, `symres` is worse than the residual hybrid. Findings, caveats and links to the theory and protocol: [docs/findings_v2.md](docs/findings_v2.md).

## Reproduce

```bash
gatedphys bench --config configs/benchmark.yaml   # 1,440 fits; about 1 h on 7 cores of an M2 laptop
gatedphys report                                  # docs/results.md, docs/figures/
```

The raw results are in `results/benchmark/` (`runs.csv`, `regimes.csv`, `leaderboard.csv`). `configs/quick.yaml` runs four simulated tasks in about 9 minutes on 7 cores. Docs: `mkdocs serve`.

## Background and citation

The library grew out of a study of rain estimation from commercial microwave links, where a gated hybrid of the ITU-R P.838-3 power law and a GRU was proposed in

> D. Jacoby, J. Ostrometzky, G. Zussman, H. Messer, "Rainfall retrieval from wireless links via hybrid learning with dynamic gating approach," ICASSP 2026.

That study, on four link archives and simulations, is kept in [`examples/cml_icassp/`](examples/cml_icassp/), and the link data appear here as the `rain_sensor`, `cml_openmesh` and `cml_openmrg` tasks. If you use this software, cite it with [`CITATION.cff`](CITATION.cff).

MIT license.

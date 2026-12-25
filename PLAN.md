# Plan: from a CML study to a hybrid physics + ML library and benchmark

## What exists (main at 034b28a)

- `src/hybrid_network/`: about 5,300 lines on one problem, rain from commercial
  microwave links (CML). An ITU-R P.838-3 power law, a GRU, and three ways of
  training a gated hybrid of the two; a link simulator; builders for four link
  archives (OpenMRG, OpenRainER, Netherlands, OpenMesh) that reduce each to a
  common four-file format; a study runner, analysis, and a generated results
  page.
- `tests/` (5 files), `results/cml/` (CSV results of the full study),
  `figures/`, `docs/PLAN.md`, `docs/RESULTS.md`.
- The built CML datasets live outside the repository under `CML_DATA_ROOT`.

The code answers one question well, but it is not reusable: the power law,
the GRU and the gate are wired to link windows, link indices and rain.

## Package

Name: `gatedphys` (import `gatedphys`). The distribution name in
`pyproject.toml` becomes `gatedphys`; the repository keeps its name. This is
a decision for the owner (see the PR).

One idea runs through the package. A task gives inputs `x`, targets `y`, and
a physics prior `P(x)` that may be wrong in some regimes. Five model families
share one interface, `model(x) -> Prediction(y, parts)`:

| family | prediction | trained |
|---|---|---|
| `physics` | `P(x; theta)` | only the learnable physical parameters `theta` |
| `nn` | `f(x)` | the network |
| `residual` | `P(x; theta) + f([x, P])` | network and `theta` |
| `gated` | `g P + (1 - g) f(x)`, `g = sigma(h([x, P, f]))` | gate, network, `theta` |
| `pinn` | `f(x)`, with a physics residual on collocation points in the loss | network and `theta` |

```python
import gatedphys as gp

task = gp.tasks.get("pendulum")
data = task.load(seed=0)
model = gp.build_model("gated", task, gp.ModelConfig())
result = gp.fit(model, data, task, gp.TrainConfig(seed=0))
print(result.metrics["test"]["nrmse"], result.metrics["test"]["gate_mean"])
```

Physics is any `torch.nn.Module` mapping raw `x` to raw `y`. Helpers wrap a
plain callable (`CallablePhysics`) or an ODE right-hand side integrated with
RK4 over a known step (`ODEPhysics`). Physical parameters declared with
`PhysicalParameter(value, learnable=True, bounds=...)` are fitted with the
rest of the model, which turns any task into an inverse problem. A task may
define `residual(fn, x)`, the physics residual of a candidate predictor on
unlabelled points (an ODE or PDE residual through autograd, or a
consistency or inequality constraint); the PINN family and the
`physics_weight` option of every family put it in the loss.

Modules: `physics`, `models`, `training` (trainer, early stopping, `TrainConfig`),
`metrics`, `config` (dataclasses, YAML), `utils` (seeding, logging),
`tasks` (base class, registry, one module per task), `bench` (runner,
statistics, report and figures), `cli`.

## Tasks

Every task has a regime where the physics prior holds and one where it does
not, labelled per sample, an in-distribution test split and an
out-of-distribution (OOD) test split.

Simulated, truth known:

| task | prior | what the prior misses | OOD split |
|---|---|---|---|
| `pendulum` | driven pendulum, linear damping | quadratic drag and Coulomb friction | stronger drive |
| `heat` | 1-D diffusion, analytic series | a local heat source | later times |
| `lotka_volterra` | classic LV | prey carrying capacity, seasonal growth | larger populations |
| `battery_sim` | SEI square-root fade with Arrhenius factor | knee after lithium plating onset | unseen temperatures |
| `rain_sensor` | inverse ITU power law | wet antenna, noise, quantisation | unseen frequency band |
| `oscillator_inverse` | linear oscillator, unknown zeta and omega | cubic stiffness at large amplitude | larger amplitude |

Real data (download scripts only, nothing large in the repository):

| task | source | license | size |
|---|---|---|---|
| `cml_openmesh` | OpenMesh NYC links (Zenodo 10.5281/zenodo.15287692), built with `examples/cml_icassp` | CC BY 4.0 | 14 MB archive, 15 MB derived |
| `cml_openmrg` | OpenMRG Gothenburg (Andersson et al. 2022, Zenodo 10.5281/zenodo.6673750) | CC BY-SA 4.0 | 73 MB derived |
| `nasa_battery` | NASA PCoE Li-ion aging, cells B0005-7, B0018 | US public domain | 56 MB |
| `solar_surfrad` | NOAA SURFRAD Boulder 1-min irradiance, 2019-2020 | US public domain | 246 MB |

## Evaluation

- Identical splits for all models of a task, fixed by the task, not the seed.
- Three seeds or more, mean and 95 % t-interval.
- OOD split per task.
- Ablations: gate (learned, fixed 0.5, gate on `x` only, no auxiliary branch
  loss) and PINN weight (0, 0.01, 0.1, 1, 10).
- Data efficiency: training fraction 0.05, 0.1, 0.25, 0.5, 1.
- Failure analysis per task: error and gate by regime, worst cases.
- One leaderboard across tasks (NRMSE = RMSE / sd of the test target, and the
  mean rank), per-task figures, gate over time.

## Tonight

1. This plan.
2. Move the CML study to `examples/cml_icassp/` unchanged.
3. Core package: physics, models, trainer, metrics, config.
4. Simulated tasks.
5. Real-data tasks and download scripts.
6. Benchmark runner, runs, report and figures.
7. Examples, flagship notebook, "bring your own physics" tutorial.
8. Tests, CI, docs, CHANGELOG, CITATION.cff, README.
9. Push the branch and open a draft PR.

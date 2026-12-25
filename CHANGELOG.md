# Changelog

## 0.2.0 (unreleased)

The repository becomes `gatedphys`, a general library and benchmark for
hybrid physics + ML models. The CML study it grew out of is kept, unchanged
in substance, in `examples/cml_icassp/`.

- Five model families behind one interface: physics only, NN only, residual
  hybrid, gated hybrid, PINN.
- Physics priors from a module, a callable or an ODE right-hand side (RK4),
  with learnable physical parameters for inverse problems and a per-task
  physics residual for PINN and physics-constrained losses.
- Common trainer with early stopping, seeding, YAML benchmark configuration,
  CLI (`gatedphys tasks | download | fit | bench | report`).
- Twelve tasks: eight simulated (pendulum, heat, heat_exact, heat_inverse,
  Lotka-Volterra, battery fade, rain sensor, oscillator inverse) and four on
  public data (OpenMesh and OpenMRG microwave links, NASA PCoE batteries,
  NOAA SURFRAD irradiance), each with regime labels and an OOD split.
- Benchmark runner with seeds and confidence intervals, gate and PINN-weight
  ablations, data-efficiency curves; generated results page and figures.
- Optional GPU training: `--device`, `TrainConfig.device` or
  `GATEDPHYS_DEVICE`; the CPU stays the default.
- Tests, CI (ruff, mypy, pytest on 3.11-3.13, docs build), mkdocs site.

## 0.1.0

- Rain from commercial microwave links: ITU power law, GRU and the gated
  hybrid on four link archives and simulations (now `examples/cml_icassp`).

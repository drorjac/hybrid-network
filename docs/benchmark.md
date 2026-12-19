# Running the benchmark

```bash
pip install -e ".[dev,data]"
gatedphys download                      # NASA batteries and SURFRAD, about 300 MB
gatedphys bench --config configs/benchmark.yaml
gatedphys report                        # docs/results.md and figures/
```

Tasks whose data are missing are skipped. The CML tasks need the datasets
built by the study in `examples/cml_icassp` under `$CML_DATA_ROOT`.

Suites:

| suite | what | fits per task |
|---|---|---|
| `main` | physics, NN, residual, gated; 5 seeds | 20 |
| `pinn` | PINN with weight 0.01, 0.1, 1, 10; 5 seeds | 20 |
| `gate` | gate on inputs only, on branch outputs only, fixed 0.5 blend, no auxiliary loss; 5 seeds | 20 |
| `curves` | the five families at 5, 10, 25 and 50 % of the training units; 3 seeds | 60 |

The `curves` suite uses the PINN weight chosen on validation by the `pinn`
suite, so run `pinn` first. Results are appended to
`results/benchmark/runs.csv` (one row per fit and split) and
`regimes.csv`; a rerun skips finished jobs. `configs/quick.yaml` runs four
simulated tasks in about 9 minutes on 7 cores.

Training: Adam, learning rate 3e-3, batch 256, 50 steps an epoch, at most
200 epochs, early stopping after 25 epochs without a lower validation MSE,
best weights restored. All models of a task see the same splits; the seed
sets the initial weights and the batch order.

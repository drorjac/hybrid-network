# Tutorial: bring your own physics

A task needs two things: `build()`, which returns the data with fixed
splits, and `physics()`, which returns the prior. This example adds Newton
cooling read by a sensor that saturates above 150 C. The prior knows
Newton's law but not the sensor, and its cooling rate `k` is unknown, so
the task is also an inverse problem. The task class is 20 lines.

```python
import numpy as np
import pandas as pd
import torch

import gatedphys as gp
from gatedphys.data import split_by_unit


@gp.tasks.register
class Cooling(gp.tasks.Task):
    name = "cooling"

    def build(self):
        rng = np.random.default_rng(0)
        x = np.c_[rng.uniform(30, 300, 5000), rng.uniform(0, 10, 5000)]  # start temperature (C), time (min)
        T = 20 + (x[:, 0] - 20) * np.exp(-0.3 * x[:, 1])  # Newton's law of cooling
        y = np.minimum(T, 150 + 0.2 * (T - 150)) + rng.normal(0, 1, len(T))  # the sensor saturates
        meta = pd.DataFrame({"unit": np.arange(5000) // 50, "regime": np.where(T < 150, "prior holds", "prior breaks")})
        hot = x[:, 0] > 250  # out of distribution: the hottest starts
        idx = np.flatnonzero(~hot)
        splits = {k: idx[v] for k, v in split_by_unit(meta.unit.to_numpy()[idx]).items()} | {"ood": np.flatnonzero(hot)}
        return gp.TaskData(x, y, splits, meta, ["T0", "t"], ["T"])

    def physics(self):
        newton = lambda x, p: 20 + (x[:, 0] - 20) * torch.exp(-p["k"] * x[:, 1])  # noqa: E731
        return gp.CallablePhysics(newton, {"k": gp.PhysicalParameter(0.1, learnable=True, positive=True)})


print(gp.compare("cooling", seeds=(0, 1, 2)).to_string())
```

What each part does:

- `x` holds the raw inputs in the units the prior expects (start
  temperature, time); `y` the raw target.
- `meta["unit"]` groups samples that must stay in one split (here blocks of
  50); `meta["regime"]` says where the prior should hold. Both feed the
  splits, the data-efficiency curves and the failure analysis.
- `splits` must contain `train`, `val`, `test`; `ood` is optional.
  `split_by_unit` deals whole units 70/15/15.
- `physics()` returns a fresh prior each call. `PhysicalParameter(...,
  learnable=True, positive=True)` makes `k` trainable and keeps it positive.

To give the PINN family a residual, add a method:

```python
    def residual(self, fn, x, physics):
        # dT/dt = -k (T - 20), through autograd on the time input
        x = x.requires_grad_(True)
        T = fn(x)[:, 0]
        dT = torch.autograd.grad(T.sum(), x, create_graph=True)[0][:, 1]
        return (dT + physics.p("k") * (T - 20))[:, None]
```

Without one, the `pinn` family trains like `nn`.

Running the file prints one row per family (mean over three seeds and the
95 % interval). In the run made for this page the gated hybrid recovered
`k = 0.301` (true 0.3); the physics-only fit also found 0.304, but its test
NRMSE was 0.170 against 0.026 for the gated model, because it cannot follow
the saturated sensor.

To put the new task into the benchmark, import its module in
`gatedphys/tasks/__init__.py` and run `gatedphys bench --tasks cooling`.

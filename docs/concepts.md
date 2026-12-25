# Concepts

## The setting

A task gives inputs $x$, targets $y$, and a physics prior $P(x;\theta)$: a
law that is right in some regimes and wrong in others. The parameters
$\theta$ may be known, or learnable, which makes the task an inverse
problem. Every model maps raw $x$ to raw $y$ and returns a `Prediction`
with the prediction and, where they exist, the physics branch, the network
branch and the gate.

## Five families

| family | prediction | trained |
|---|---|---|
| `physics` | $P(x;\theta)$ | the learnable $\theta$ only |
| `nn` | $f(x)$ | the network |
| `residual` | $P(x;\theta) + f([x, P])$ | network and $\theta$; the correction starts at zero |
| `gated` | $g\,P + (1-g)\,f(x)$, $g = \sigma(h([x, P, f]))$ | gate, network and $\theta$ |
| `pinn` | $f(x)$, with the physics residual in the loss | network and $\theta$ |

Networks are MLPs (two hidden layers of 64 SiLU units by default) on
standardised inputs and outputs; the scales come from the training split.
The gate is a one-hidden-layer network of 16 tanh units ending in a
sigmoid. What it sees is an option: `all` (inputs and both branch outputs),
`x`, `preds`, or `fixed` (no gate, a constant blend).

## Loss

In standardised target units,

$$
\mathcal L = \mathrm{MSE}(\hat y, y)
  + \lambda_{\text{aux}} \big[\mathrm{MSE}(P, y) + \mathrm{MSE}(f, y)\big]
  + \lambda_{\text{phys}}\, \overline{(r(x_c) / s_y)^2},
$$

where the auxiliary term (gated family only, $\lambda_{\text{aux}} = 0.1$)
keeps both branches learning when the gate saturates, and $r(x_c)$ is the
task's physics residual at unlabelled collocation points $x_c$. The PINN
family uses $\lambda_{\text{phys}} = 1$ by default; the benchmark picks it
per task on the validation split from $\{0.01, 0.1, 1, 10\}$.

## Physics priors

```python
import torch
import gatedphys as gp

# a function of x and the parameters
law = gp.CallablePhysics(
    lambda x, p: p["k"] * x[:, :1] ** p["alpha"],
    {"k": gp.PhysicalParameter(0.2, learnable=True, positive=True),
     "alpha": gp.PhysicalParameter(1.1)},
)

# one step of an ODE: x[:, state_cols] is the state, other columns reach the rhs
def rhs(s, x, tau, p):
    return torch.stack([s[:, 1], -p["w2"] * torch.sin(s[:, 0])], dim=1)

pendulum = gp.ODEPhysics(rhs, state_cols=[0, 1], dt=0.25,
                         params={"w2": gp.PhysicalParameter(4.0)})
```

Or subclass `gp.Physics` and write `forward(x)`. Any `torch.nn.Module` that
maps `x` to `y` works.

## Residuals

A task may define `residual(fn, x, physics)`, the physics residual of a
predictor `fn` at inputs `x`, in the units of the target. The tasks use
three kinds:

- a differential residual through autograd (`heat`: $u_t - D u_{xx}$ plus
  boundary and initial conditions);
- the trapezoid residual of an ODE step (`pendulum`, `lotka_volterra`,
  `oscillator_inverse`), provided by `ODEPhysics.step_residual`;
- constraints: non-negativity, monotone capacity, a clear-sky upper bound,
  or consistency with the law where it is known to hold (`battery_sim`,
  `nasa_battery`, `rain_sensor`, `solar_surfrad`, the CML tasks).

On the tasks of the third kind the `pinn` family is a physics-constrained
network rather than a PINN in the narrow sense; the results page says which
is which.

## Splits

Each task fixes `train`, `val`, `test` (in distribution) and `ood` once;
they do not depend on the model or the seed. Whole units (trajectories,
days, cells, time blocks) go to one split, and the data-efficiency curves
subsample whole training units. Every sample carries a `regime` label that
says whether the prior is expected to hold there.

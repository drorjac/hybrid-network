# V2 confirmatory results

Analysis of `docs/protocol_v2.md` Sections 5 to 8 with amendment 1, on `results/v2_confirm`. NRMSE values are failure-penalised (amendment A1). Results on `real_gas` measure density extrapolation on unseen isotherms (A6).

## Primary outcomes

| id | comparison | split | ratio | lo | hi | df | null_ratio | p | fail_a | fail_b | level | rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PR1 | symres / residual | ood | 0.6927 | 0.6432 | 0.7459 | 7.3602 | 1.1000 | 0.0000 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] | 0.0125 | True |
| PR2 | symres / residual | test | 1.0169 | 0.9976 | 1.0366 | 7.8318 | 1.1000 | 0.0000 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] | 0.0250 | True |
| PR3 | mixture / gated | ood | 0.4485 | 0.4066 | 0.4946 | 14.7140 | 1.0000 | 0.0000 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] | 0.0083 | True |

PR1s (superiority, gatekeeping): tested = True, p = 0.0000, level = 0.0125, rejected = True.

### Task-level ratios, PR1

| task | ratio | lo | hi | flag |
|---|---|---|---|---|
| battery_sim | 1.033 | 0.980 | 1.089 | False |
| heat | 0.313 | 0.217 | 0.450 | False |
| heat_exact | 0.977 | 0.948 | 1.007 | False |
| heat_inverse | 0.348 | 0.287 | 0.422 | False |
| lotka_volterra | 0.987 | 0.976 | 0.997 | False |
| oscillator_inverse | 0.293 | 0.262 | 0.328 | False |
| pendulum | 0.917 | 0.898 | 0.937 | False |
| pendulum_drag | 0.886 | 0.852 | 0.921 | False |
| pendulum_drag_inverse | 0.951 | 0.922 | 0.981 | False |
| pendulum_magnet | 1.457 | 1.336 | 1.590 | True |
| rain_sensor | 1.466 | 0.600 | 3.583 | True |
| real_gas | 0.232 | 0.166 | 0.326 | False |

### Task-level ratios, PR2

| task | ratio | lo | hi | flag |
|---|---|---|---|---|
| battery_sim | 1.025 | 1.009 | 1.041 | False |
| heat | 0.980 | 0.930 | 1.033 | False |
| heat_exact | 0.992 | 0.978 | 1.006 | False |
| heat_inverse | 0.896 | 0.712 | 1.128 | False |
| lotka_volterra | 0.998 | 0.993 | 1.003 | False |
| oscillator_inverse | 0.988 | 0.981 | 0.996 | False |
| pendulum | 0.981 | 0.979 | 0.984 | False |
| pendulum_drag | 0.982 | 0.975 | 0.988 | False |
| pendulum_drag_inverse | 0.988 | 0.981 | 0.995 | False |
| pendulum_magnet | 1.216 | 1.119 | 1.321 | True |
| rain_sensor | 1.255 | 1.137 | 1.384 | True |
| real_gas | 0.957 | 0.904 | 1.014 | False |

### Task-level ratios, PR3

| task | ratio | lo | hi | flag |
|---|---|---|---|---|
| battery_sim | 0.974 | 0.914 | 1.037 | False |
| heat | 0.237 | 0.100 | 0.563 | False |
| heat_exact | 0.207 | 0.139 | 0.308 | False |
| heat_inverse | 0.167 | 0.089 | 0.315 | False |
| lotka_volterra | 0.926 | 0.897 | 0.955 | False |
| oscillator_inverse | 0.229 | 0.189 | 0.279 | False |
| pendulum | 0.526 | 0.484 | 0.571 | False |
| pendulum_drag | 0.533 | 0.474 | 0.598 | False |
| pendulum_drag_inverse | 0.646 | 0.591 | 0.706 | False |
| pendulum_magnet | 0.932 | 0.829 | 1.049 | False |
| rain_sensor | 1.338 | 0.531 | 3.374 | True |
| real_gas | 0.173 | 0.128 | 0.233 | False |

## Sensitivity analyses

- PR1: random effects 0.693 [0.455, 1.054]; without heat_exact 0.671; bootstrap interval [0.659, 0.734].
- PR2: random effects 1.017 [0.956, 1.081]; without heat_exact 1.019; bootstrap interval [1.001, 1.030].
- PR3: random effects 0.448 [0.276, 0.728]; without heat_exact 0.481; bootstrap interval [0.414, 0.487].

### Per-dataset log ratios, PR1

| task | 1001 | 1002 | 1003 | 1004 | 1005 |
|---|---|---|---|---|---|
| battery_sim | -0.022 | 0.024 | 0.055 | 0.015 | 0.091 |
| heat | -0.800 | -1.411 | -0.926 | -1.204 | -1.472 |
| heat_exact | -0.002 | -0.021 | -0.014 | -0.065 | -0.014 |
| heat_inverse | -1.083 | -0.911 | -1.230 | -0.881 | -1.172 |
| lotka_volterra | -0.008 | -0.022 | -0.013 | -0.022 | -0.002 |
| oscillator_inverse | -1.172 | -1.229 | -1.286 | -1.335 | -1.110 |
| pendulum | -0.102 | -0.108 | -0.074 | -0.070 | -0.078 |
| pendulum_drag | -0.105 | -0.121 | -0.175 | -0.096 | -0.108 |
| pendulum_drag_inverse | -0.064 | -0.030 | -0.045 | -0.086 | -0.025 |
| pendulum_magnet | 0.388 | 0.453 | 0.269 | 0.354 | 0.418 |
| rain_sensor | 1.623 | 0.341 | -0.103 | -0.118 | 0.169 |
| real_gas | -1.701 | -1.137 | -1.782 | -1.374 | -1.303 |

### Per-dataset log ratios, PR2

| task | 1001 | 1002 | 1003 | 1004 | 1005 |
|---|---|---|---|---|---|
| battery_sim | 0.045 | 0.014 | 0.013 | 0.023 | 0.028 |
| heat | -0.012 | -0.062 | 0.010 | -0.066 | 0.028 |
| heat_exact | -0.004 | -0.000 | -0.028 | -0.007 | -0.001 |
| heat_inverse | -0.046 | 0.022 | -0.099 | -0.431 | 0.004 |
| lotka_volterra | 0.005 | -0.005 | -0.004 | -0.004 | -0.001 |
| oscillator_inverse | -0.021 | -0.004 | -0.013 | -0.012 | -0.009 |
| pendulum | -0.019 | -0.022 | -0.018 | -0.016 | -0.019 |
| pendulum_drag | -0.019 | -0.012 | -0.025 | -0.016 | -0.022 |
| pendulum_drag_inverse | -0.013 | -0.010 | -0.007 | -0.021 | -0.009 |
| pendulum_magnet | 0.209 | 0.299 | 0.122 | 0.157 | 0.190 |
| rain_sensor | 0.222 | 0.287 | 0.207 | 0.310 | 0.108 |
| real_gas | -0.041 | 0.015 | -0.022 | -0.110 | -0.061 |

### Per-dataset log ratios, PR3

| task | 1001 | 1002 | 1003 | 1004 | 1005 |
|---|---|---|---|---|---|
| battery_sim | -0.053 | 0.046 | -0.045 | -0.083 | 0.002 |
| heat | -0.963 | -2.144 | -1.843 | -1.769 | -0.470 |
| heat_exact | -1.701 | -1.959 | -1.660 | -1.097 | -1.460 |
| heat_inverse | -1.840 | -1.317 | -1.695 | -2.629 | -1.466 |
| lotka_volterra | -0.082 | -0.072 | -0.045 | -0.115 | -0.072 |
| oscillator_inverse | -1.368 | -1.631 | -1.593 | -1.512 | -1.256 |
| pendulum | -0.634 | -0.711 | -0.647 | -0.538 | -0.684 |
| pendulum_drag | -0.535 | -0.785 | -0.630 | -0.599 | -0.601 |
| pendulum_drag_inverse | -0.468 | -0.445 | -0.459 | -0.498 | -0.314 |
| pendulum_magnet | 0.004 | 0.029 | -0.166 | -0.045 | -0.174 |
| rain_sensor | 0.222 | -0.603 | 1.468 | 0.247 | 0.122 |
| real_gas | -1.801 | -2.144 | -1.687 | -1.640 | -1.505 |

## Secondary tests (amendment A2)

| id | mean | p | n | fail_a | fail_b | level | rejected |
|---|---|---|---|---|---|---|---|
| S1b-zeta | -1.3528 | 0.0000 | 5 | 0/5 [0.00, 0.52] | 0/5 [0.00, 0.52] | 0.0083 | True |
| S1b-omega | -0.2255 | 0.0000 | 5 | 0/5 [0.00, 0.52] | 0/5 [0.00, 0.52] | 0.0063 | True |
| S1b-gamma | -2.2505 | 0.0000 | 5 | 0/5 [0.00, 0.52] | 0/5 [0.00, 0.52] | 0.0125 | True |
| S3 | 0.3765 | 0.9996 | 5 | 0/5 [0.00, 0.52] | 0/5 [0.00, 0.52] | 0.0250 | False |
| S4 | 0.0002 | 0.0000 | 5 | 0/5 [0.00, 0.52] | 0/5 [0.00, 0.52] | 0.0050 | True |

Manipulation check on `pendulum_drag_inverse`: residual gamma error 2.262, lower 95 % bound 2.112; diagnostic for absorption: True.

## Recovery on oracle-library tasks (S1a)

| task | variant | metric | mean | lo | hi | failures |
|---|---|---|---|---|---|---|
| oscillator_inverse | symres | sym_f1 | 1.000 | 1.000 | 1.000 | 0/5 [0.00, 0.52] |
| oscillator_inverse | symres | sym_coef_err | 0.005 | -0.001 | 0.011 | 0/5 [0.00, 0.52] |
| oscillator_inverse | symres:nonet | sym_f1 | 1.000 | 1.000 | 1.000 | 0/5 [0.00, 0.52] |
| oscillator_inverse | symres:nonet | sym_coef_err | 0.005 | -0.001 | 0.011 | 0/5 [0.00, 0.52] |
| lotka_volterra | symres | sym_f1 | 0.920 | 0.784 | 1.056 | 0/5 [0.00, 0.52] |
| lotka_volterra | symres | sym_coef_err | 0.053 | -0.032 | 0.137 | 0/5 [0.00, 0.52] |
| lotka_volterra | symres:nonet | sym_f1 | 0.920 | 0.784 | 1.056 | 0/5 [0.00, 0.52] |
| lotka_volterra | symres:nonet | sym_coef_err | 0.053 | -0.032 | 0.137 | 0/5 [0.00, 0.52] |
| pendulum_drag | symres | sym_f1 | 1.000 | 1.000 | 1.000 | 0/5 [0.00, 0.52] |
| pendulum_drag | symres | sym_coef_err | 0.001 | 0.000 | 0.001 | 0/5 [0.00, 0.52] |
| pendulum_drag | symres:nonet | sym_f1 | 1.000 | 1.000 | 1.000 | 0/5 [0.00, 0.52] |
| pendulum_drag | symres:nonet | sym_coef_err | 0.001 | 0.000 | 0.001 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | symres | sym_f1 | 1.000 | 1.000 | 1.000 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | symres | sym_coef_err | 0.002 | 0.000 | 0.004 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | symres:nonet | sym_f1 | 1.000 | 1.000 | 1.000 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | symres:nonet | sym_coef_err | 0.002 | 0.000 | 0.004 | 0/5 [0.00, 0.52] |
| real_gas | symres | sym_f1 | 0.522 | 0.342 | 0.702 | 0/5 [0.00, 0.52] |
| real_gas | symres | sym_coef_err | 0.413 | -0.141 | 0.966 | 0/5 [0.00, 0.52] |
| real_gas | symres:nonet | sym_f1 | 0.522 | 0.342 | 0.702 | 0/5 [0.00, 0.52] |
| real_gas | symres:nonet | sym_coef_err | 0.413 | -0.141 | 0.966 | 0/5 [0.00, 0.52] |

## Relative physical-parameter errors (S1b estimates)

Failure-penalised (A1); `symres:nonet` is shown next to `symres`.

| task | param | variant | rel_err | lo | hi | failures |
|---|---|---|---|---|---|---|
| oscillator_inverse | zeta | symres | 0.003 | -0.000 | 0.007 | 0/5 [0.00, 0.52] |
| oscillator_inverse | zeta | symres:nonet | 0.003 | -0.000 | 0.007 | 0/5 [0.00, 0.52] |
| oscillator_inverse | zeta | residual | 1.356 | 1.318 | 1.394 | 0/5 [0.00, 0.52] |
| oscillator_inverse | zeta | physics | 0.053 | 0.038 | 0.067 | 0/5 [0.00, 0.52] |
| oscillator_inverse | omega | symres | 0.000 | 0.000 | 0.001 | 0/5 [0.00, 0.52] |
| oscillator_inverse | omega | symres:nonet | 0.000 | 0.000 | 0.001 | 0/5 [0.00, 0.52] |
| oscillator_inverse | omega | residual | 0.226 | 0.222 | 0.229 | 0/5 [0.00, 0.52] |
| oscillator_inverse | omega | physics | 0.066 | 0.058 | 0.074 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | gamma | symres | 0.011 | 0.002 | 0.021 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | gamma | symres:nonet | 0.011 | 0.002 | 0.021 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | gamma | residual | 2.262 | 2.112 | 2.412 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | gamma | physics | 3.994 | 3.830 | 4.158 | 0/5 [0.00, 0.52] |

## Misspecified library (S2)

| task | ood_ratio | lo | hi | failures |
|---|---|---|---|---|
| oscillator_inverse | 2.628 | 2.501 | 2.761 | 0/5 [0.00, 0.52] |
| lotka_volterra | 1.283 | 1.241 | 1.326 | 0/5 [0.00, 0.52] |
| pendulum_drag | 1.025 | 0.977 | 1.076 | 0/5 [0.00, 0.52] |
| pendulum_drag_inverse | 1.099 | 1.059 | 1.141 | 0/5 [0.00, 0.52] |
| real_gas | 2.895 | 2.449 | 3.423 | 0/5 [0.00, 0.52] |

Measured minus predicted parameter bias (absolute):

| task | name | mean | lo | hi |
|---|---|---|---|---|
| lotka_volterra | prey:u | 0.005 | 0.003 | 0.007 |
| lotka_volterra | prey:u cos | 0.003 | n/a | n/a |
| lotka_volterra | prey:u v | 0.006 | 0.005 | 0.008 |
| lotka_volterra | prey:u v sin | 0.007 | 0.007 | 0.007 |
| lotka_volterra | prey:u^2 cos | 0.001 | -0.003 | 0.004 |
| lotka_volterra | prey:v | 0.013 | 0.011 | 0.015 |
| lotka_volterra | prey:v cos | 0.003 | n/a | n/a |
| lotka_volterra | prey:v sin | 0.014 | 0.011 | 0.017 |
| lotka_volterra | prey:v^2 | 0.001 | -0.000 | 0.001 |
| lotka_volterra | prey:v^2 sin | 0.007 | 0.006 | 0.008 |
| oscillator_inverse | omega | 0.005 | 0.004 | 0.006 |
| oscillator_inverse | zeta | 0.001 | 0.000 | 0.001 |
| pendulum_drag | omega:omega | 0.025 | 0.023 | 0.026 |
| pendulum_drag | omega:omega^3 | 0.026 | 0.026 | 0.026 |
| pendulum_drag | omega:tanh(omega/0.1) | 0.011 | 0.010 | 0.012 |
| pendulum_drag_inverse | gamma | 0.024 | 0.023 | 0.026 |
| pendulum_drag_inverse | omega:omega^3 | 0.026 | 0.026 | 0.026 |
| pendulum_drag_inverse | omega:tanh(omega/0.1) | 0.010 | 0.009 | 0.011 |
| real_gas | p:r | 0.004 | 0.002 | 0.006 |
| real_gas | p:r^3 | 0.001 | 0.000 | 0.002 |
| real_gas | p:tau r | 0.005 | 0.004 | 0.007 |
| real_gas | p:tau r^4 | 0.000 | 0.000 | 0.000 |
| real_gas | p:tau^2 r | 0.002 | -0.003 | 0.008 |
| real_gas | p:tau^2 r^2 | 0.002 | 0.001 | 0.002 |

## Matched baselines (S5)

| comparison | split | ratio | lo | hi | fail_a | fail_b |
|---|---|---|---|---|---|---|
| symres / symres:nonet | test | 0.902 | 0.894 | 0.911 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] |
| symres / symres:nonet | ood | 0.964 | 0.954 | 0.974 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] |
| symres / symres:nolib | test | 0.894 | 0.853 | 0.937 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] |
| symres / symres:nolib | ood | 0.379 | 0.360 | 0.398 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] |
| mixture / mixture:stack | test | 0.884 | 0.878 | 0.891 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] |
| mixture / mixture:stack | ood | 0.985 | 0.923 | 1.052 | 0/60 [0.00, 0.06] | 0/60 [0.00, 0.06] |

## Failures and alpha fallbacks

| variant | failed | planned | rate | lo | hi | alpha_fallback |
|---|---|---|---|---|---|---|
| gated | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| mixture | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| mixture:stack | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| nn | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| physics | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| pinn | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| residual | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| symres | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| symres:libminus | 0 | 25 | 0.000 | 0.000 | 0.137 | 0 |
| symres:nolib | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |
| symres:nonet | 0 | 60 | 0.000 | 0.000 | 0.060 | 0 |

### Alpha fallbacks per task and variant (A5)

| task | label | fallbacks | fits |
|---|---|---|---|
| battery_sim | mixture | 0 | 5 |
| battery_sim | mixture:stack | 0 | 5 |
| battery_sim | symres | 0 | 5 |
| battery_sim | symres:nolib | 0 | 5 |
| battery_sim | symres:nonet | 0 | 5 |
| heat | mixture | 0 | 5 |
| heat | mixture:stack | 0 | 5 |
| heat | symres | 0 | 5 |
| heat | symres:nolib | 0 | 5 |
| heat | symres:nonet | 0 | 5 |
| heat_exact | mixture | 0 | 5 |
| heat_exact | mixture:stack | 0 | 5 |
| heat_exact | symres | 0 | 5 |
| heat_exact | symres:nolib | 0 | 5 |
| heat_exact | symres:nonet | 0 | 5 |
| heat_inverse | mixture | 0 | 5 |
| heat_inverse | mixture:stack | 0 | 5 |
| heat_inverse | symres | 0 | 5 |
| heat_inverse | symres:nolib | 0 | 5 |
| heat_inverse | symres:nonet | 0 | 5 |
| lotka_volterra | mixture | 0 | 5 |
| lotka_volterra | mixture:stack | 0 | 5 |
| lotka_volterra | symres | 0 | 5 |
| lotka_volterra | symres:libminus | 0 | 5 |
| lotka_volterra | symres:nolib | 0 | 5 |
| lotka_volterra | symres:nonet | 0 | 5 |
| oscillator_inverse | mixture | 0 | 5 |
| oscillator_inverse | mixture:stack | 0 | 5 |
| oscillator_inverse | symres | 0 | 5 |
| oscillator_inverse | symres:libminus | 0 | 5 |
| oscillator_inverse | symres:nolib | 0 | 5 |
| oscillator_inverse | symres:nonet | 0 | 5 |
| pendulum | mixture | 0 | 5 |
| pendulum | mixture:stack | 0 | 5 |
| pendulum | symres | 0 | 5 |
| pendulum | symres:nolib | 0 | 5 |
| pendulum | symres:nonet | 0 | 5 |
| pendulum_drag | mixture | 0 | 5 |
| pendulum_drag | mixture:stack | 0 | 5 |
| pendulum_drag | symres | 0 | 5 |
| pendulum_drag | symres:libminus | 0 | 5 |
| pendulum_drag | symres:nolib | 0 | 5 |
| pendulum_drag | symres:nonet | 0 | 5 |
| pendulum_drag_inverse | mixture | 0 | 5 |
| pendulum_drag_inverse | mixture:stack | 0 | 5 |
| pendulum_drag_inverse | symres | 0 | 5 |
| pendulum_drag_inverse | symres:libminus | 0 | 5 |
| pendulum_drag_inverse | symres:nolib | 0 | 5 |
| pendulum_drag_inverse | symres:nonet | 0 | 5 |
| pendulum_magnet | mixture | 0 | 5 |
| pendulum_magnet | mixture:stack | 0 | 5 |
| pendulum_magnet | symres | 0 | 5 |
| pendulum_magnet | symres:nolib | 0 | 5 |
| pendulum_magnet | symres:nonet | 0 | 5 |
| rain_sensor | mixture | 0 | 5 |
| rain_sensor | mixture:stack | 0 | 5 |
| rain_sensor | symres | 0 | 5 |
| rain_sensor | symres:nolib | 0 | 5 |
| rain_sensor | symres:nonet | 0 | 5 |
| real_gas | mixture | 0 | 5 |
| real_gas | mixture:stack | 0 | 5 |
| real_gas | symres | 0 | 5 |
| real_gas | symres:libminus | 0 | 5 |
| real_gas | symres:nolib | 0 | 5 |
| real_gas | symres:nonet | 0 | 5 |

## Mechanism checks (S6)

### Kappa per split

| label | split | count | mean | 25% | 50% | 75% |
|---|---|---|---|---|---|---|
| mixture | ood | 60.000 | 0.639 | 0.115 | 0.897 | 0.988 |
| mixture | test | 60.000 | 0.920 | 0.973 | 0.998 | 1.000 |
| mixture | train | 60.000 | 0.999 | 0.999 | 0.999 | 1.000 |
| mixture | val | 60.000 | 0.923 | 0.969 | 0.999 | 1.000 |
| symres | ood | 60.000 | 0.639 | 0.115 | 0.897 | 0.988 |
| symres | test | 60.000 | 0.920 | 0.973 | 0.998 | 1.000 |
| symres | train | 60.000 | 0.999 | 0.999 | 0.999 | 1.000 |
| symres | val | 60.000 | 0.923 | 0.969 | 0.999 | 1.000 |

### Kappa by distance bin (distance over the kernel radius)

| variant | split | distance_bin | n | kappa_mean |
|---|---|---|---|---|
| mixture | ood | [0.0, 1.0) | 253941.000 | 1.000 |
| mixture | ood | [1.0, 1.5) | 84235.000 | 0.875 |
| mixture | ood | [1.5, 2.0) | 33431.000 | 0.403 |
| mixture | ood | [2.0, 3.0) | 8916.000 | 0.047 |
| mixture | ood | [3.0, inf) | 19776.000 | 0.000 |
| mixture | test | [0.0, 1.0) | 120457.000 | 1.000 |
| mixture | test | [1.0, 1.5) | 4482.000 | 0.918 |
| mixture | test | [1.5, 2.0) | 1264.000 | 0.373 |
| mixture | test | [2.0, 3.0) | 516.000 | 0.054 |
| mixture | test | [3.0, inf) | 212.000 | 0.000 |
| mixture:stack | ood | [0.0, 1.0) | 253941.000 | 1.000 |
| mixture:stack | ood | [1.0, 1.5) | 84235.000 | 0.875 |
| mixture:stack | ood | [1.5, 2.0) | 33431.000 | 0.403 |
| mixture:stack | ood | [2.0, 3.0) | 8916.000 | 0.047 |
| mixture:stack | ood | [3.0, inf) | 19776.000 | 0.000 |
| mixture:stack | test | [0.0, 1.0) | 120457.000 | 1.000 |
| mixture:stack | test | [1.0, 1.5) | 4482.000 | 0.918 |
| mixture:stack | test | [1.5, 2.0) | 1264.000 | 0.373 |
| mixture:stack | test | [2.0, 3.0) | 516.000 | 0.054 |
| mixture:stack | test | [3.0, inf) | 212.000 | 0.000 |
| symres | ood | [0.0, 1.0) | 253941.000 | 1.000 |
| symres | ood | [1.0, 1.5) | 84235.000 | 0.875 |
| symres | ood | [1.5, 2.0) | 33431.000 | 0.403 |
| symres | ood | [2.0, 3.0) | 8916.000 | 0.047 |
| symres | ood | [3.0, inf) | 19776.000 | 0.000 |
| symres | test | [0.0, 1.0) | 120457.000 | 1.000 |
| symres | test | [1.0, 1.5) | 4482.000 | 0.918 |
| symres | test | [1.5, 2.0) | 1264.000 | 0.373 |
| symres | test | [2.0, 3.0) | 516.000 | 0.054 |
| symres | test | [3.0, inf) | 212.000 | 0.000 |
| symres:libminus | ood | [0.0, 1.0) | 147510.000 | 1.000 |
| symres:libminus | ood | [1.0, 1.5) | 9829.000 | 0.928 |
| symres:libminus | ood | [1.5, 2.0) | 2007.000 | 0.380 |
| symres:libminus | ood | [2.0, 3.0) | 1577.000 | 0.040 |
| symres:libminus | ood | [3.0, inf) | 1308.000 | 0.000 |
| symres:libminus | test | [0.0, 1.0) | 40665.000 | 1.000 |
| symres:libminus | test | [1.0, 1.5) | 354.000 | 0.921 |
| symres:libminus | test | [1.5, 2.0) | 32.000 | 0.471 |
| symres:nolib | ood | [0.0, 1.0) | 253941.000 | 1.000 |
| symres:nolib | ood | [1.0, 1.5) | 84235.000 | 0.875 |
| symres:nolib | ood | [1.5, 2.0) | 33431.000 | 0.403 |
| symres:nolib | ood | [2.0, 3.0) | 8916.000 | 0.047 |
| symres:nolib | ood | [3.0, inf) | 19776.000 | 0.000 |
| symres:nolib | test | [0.0, 1.0) | 120457.000 | 1.000 |
| symres:nolib | test | [1.0, 1.5) | 4482.000 | 0.918 |
| symres:nolib | test | [1.5, 2.0) | 1264.000 | 0.373 |
| symres:nolib | test | [2.0, 3.0) | 516.000 | 0.054 |
| symres:nolib | test | [3.0, inf) | 212.000 | 0.000 |

### Mixture weights on OOD rows with kappa < 0.1 against the stacking weights

| task | variant | data_seed | n_low | weights_low_kappa | w_bar | l1 |
|---|---|---|---|---|---|---|
| battery_sim | mixture:stack | 1001 | 21 | [0.9862, 0.0138, 0.0] | [0.9862, 0.0138, 0.0] | 0.000 |
| battery_sim | mixture:stack | 1003 | 4 | [0.0, 0.0185, 0.9815] | [0.0, 0.0185, 0.9815] | 0.000 |
| battery_sim | mixture:stack | 1004 | 4 | [0.1059, 0.0, 0.8941] | [0.1059, 0.0, 0.8941] | 0.000 |
| battery_sim | mixture | 1001 | 21 | [0.9666, 0.0133, 0.0201] | [0.9862, 0.0138, 0.0] | 0.040 |
| battery_sim | mixture | 1003 | 4 | [0.0531, 0.0175, 0.9294] | [0.0, 0.0185, 0.9815] | 0.106 |
| battery_sim | mixture | 1004 | 4 | [0.1663, 0.0, 0.8337] | [0.1059, 0.0, 0.8941] | 0.121 |
| heat | mixture:stack | 1001 | 1296 | [0.2792, 0.0008, 0.72] | [0.2792, 0.0008, 0.72] | 0.000 |
| heat | mixture:stack | 1002 | 1296 | [0.9561, 0.0023, 0.0416] | [0.9561, 0.0023, 0.0416] | 0.000 |
| heat | mixture:stack | 1003 | 1296 | [0.1098, 0.0, 0.8902] | [0.1098, 0.0, 0.8902] | 0.000 |
| heat | mixture:stack | 1004 | 1154 | [0.6354, 0.0, 0.3646] | [0.6354, 0.0, 0.3646] | 0.000 |
| heat | mixture:stack | 1005 | 1140 | [0.8756, 0.0, 0.1244] | [0.8756, 0.0, 0.1244] | 0.000 |
| heat | mixture | 1001 | 1296 | [0.2793, 0.0008, 0.7199] | [0.2792, 0.0008, 0.72] | 0.000 |
| heat | mixture | 1002 | 1296 | [0.9561, 0.0023, 0.0416] | [0.9561, 0.0023, 0.0416] | 0.000 |
| heat | mixture | 1003 | 1296 | [0.1098, 0.0001, 0.8901] | [0.1098, 0.0, 0.8902] | 0.000 |
| heat | mixture | 1004 | 1154 | [0.6344, 0.0, 0.3656] | [0.6354, 0.0, 0.3646] | 0.002 |
| heat | mixture | 1005 | 1140 | [0.8756, 0.0, 0.1244] | [0.8756, 0.0, 0.1244] | 0.000 |
| heat_exact | mixture:stack | 1001 | 1122 | [1.0, 0.0, 0.0] | [1.0, 0.0, 0.0] | 0.000 |
| heat_exact | mixture:stack | 1002 | 1090 | [1.0, 0.0, 0.0] | [1.0, 0.0, 0.0] | 0.000 |
| heat_exact | mixture:stack | 1003 | 1296 | [0.9967, 0.0033, 0.0] | [0.9967, 0.0033, 0.0] | 0.000 |
| heat_exact | mixture:stack | 1004 | 1154 | [1.0, 0.0, 0.0] | [1.0, 0.0, 0.0] | 0.000 |
| heat_exact | mixture:stack | 1005 | 1122 | [0.9296, 0.0, 0.0704] | [0.9296, 0.0, 0.0704] | 0.000 |
| heat_exact | mixture | 1001 | 1122 | [0.9971, 0.0, 0.0029] | [1.0, 0.0, 0.0] | 0.006 |
| heat_exact | mixture | 1002 | 1090 | [0.9998, 0.0002, 0.0] | [1.0, 0.0, 0.0] | 0.000 |
| heat_exact | mixture | 1003 | 1296 | [0.9966, 0.0033, 0.0001] | [0.9967, 0.0033, 0.0] | 0.000 |
| heat_exact | mixture | 1004 | 1154 | [1.0, 0.0, 0.0] | [1.0, 0.0, 0.0] | 0.000 |
| heat_exact | mixture | 1005 | 1122 | [0.9285, 0.0001, 0.0715] | [0.9296, 0.0, 0.0704] | 0.002 |
| heat_inverse | mixture:stack | 1001 | 1106 | [0.9511, 0.0009, 0.048] | [0.9511, 0.0009, 0.048] | 0.000 |
| heat_inverse | mixture:stack | 1002 | 1106 | [0.407, 0.0, 0.5931] | [0.4069, 0.0, 0.5931] | 0.000 |
| heat_inverse | mixture:stack | 1003 | 1282 | [0.9541, 0.002, 0.0439] | [0.9541, 0.002, 0.0439] | 0.000 |
| heat_inverse | mixture:stack | 1004 | 1296 | [0.001, 0.0, 0.999] | [0.001, 0.0, 0.999] | 0.000 |
| heat_inverse | mixture:stack | 1005 | 1122 | [0.0143, 0.0014, 0.9843] | [0.0143, 0.0014, 0.9843] | 0.000 |
| heat_inverse | mixture | 1001 | 1106 | [0.9512, 0.0009, 0.0479] | [0.9511, 0.0009, 0.048] | 0.000 |
| heat_inverse | mixture | 1002 | 1106 | [0.4074, 0.0001, 0.5925] | [0.4069, 0.0, 0.5931] | 0.001 |
| heat_inverse | mixture | 1003 | 1282 | [0.953, 0.0021, 0.0449] | [0.9541, 0.002, 0.0439] | 0.002 |
| heat_inverse | mixture | 1004 | 1296 | [0.001, 0.0001, 0.999] | [0.001, 0.0, 0.999] | 0.000 |
| heat_inverse | mixture | 1005 | 1122 | [0.0143, 0.0014, 0.9843] | [0.0143, 0.0014, 0.9843] | 0.000 |
| lotka_volterra | mixture:stack | 1001 | 45 | [0.5, 0.5, 0.0] | [0.5, 0.5, 0.0] | 0.000 |
| lotka_volterra | mixture:stack | 1002 | 38 | [0.4438, 0.4438, 0.1124] | [0.4438, 0.4438, 0.1124] | 0.000 |
| lotka_volterra | mixture:stack | 1003 | 8 | [0.5, 0.5, 0.0] | [0.5, 0.5, 0.0] | 0.000 |
| lotka_volterra | mixture:stack | 1004 | 67 | [0.5, 0.5, 0.0] | [0.5, 0.5, 0.0] | 0.000 |
| lotka_volterra | mixture:stack | 1005 | 41 | [0.3333, 0.3333, 0.3333] | [0.3333, 0.3333, 0.3333] | 0.000 |
| lotka_volterra | mixture | 1001 | 45 | [0.5101, 0.4898, 0.0001] | [0.5, 0.5, 0.0] | 0.020 |
| lotka_volterra | mixture | 1002 | 38 | [0.4418, 0.4446, 0.1136] | [0.4438, 0.4438, 0.1124] | 0.004 |
| lotka_volterra | mixture | 1003 | 8 | [0.4977, 0.5023, 0.0] | [0.5, 0.5, 0.0] | 0.005 |
| lotka_volterra | mixture | 1004 | 67 | [0.5038, 0.4962, 0.0] | [0.5, 0.5, 0.0] | 0.008 |
| lotka_volterra | mixture | 1005 | 41 | [0.3288, 0.3368, 0.3344] | [0.3333, 0.3333, 0.3333] | 0.009 |
| oscillator_inverse | mixture:stack | 1001 | 237 | [0.5, 0.5, 0.0] | [0.5, 0.5, 0.0] | 0.000 |
| oscillator_inverse | mixture:stack | 1002 | 319 | [0.3692, 0.3692, 0.2616] | [0.3692, 0.3692, 0.2616] | 0.000 |
| oscillator_inverse | mixture:stack | 1003 | 274 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| oscillator_inverse | mixture:stack | 1004 | 280 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| oscillator_inverse | mixture:stack | 1005 | 238 | [0.5, 0.5, 0.0] | [0.5, 0.5, 0.0] | 0.000 |
| oscillator_inverse | mixture | 1001 | 237 | [0.5, 0.5, 0.0] | [0.5, 0.5, 0.0] | 0.000 |
| oscillator_inverse | mixture | 1002 | 319 | [0.3693, 0.3683, 0.2624] | [0.3692, 0.3692, 0.2616] | 0.002 |
| oscillator_inverse | mixture | 1003 | 274 | [0.0, 0.0, 0.9999] | [0.0, 0.0, 1.0] | 0.000 |
| oscillator_inverse | mixture | 1004 | 280 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| oscillator_inverse | mixture | 1005 | 238 | [0.5003, 0.4996, 0.0] | [0.5, 0.5, 0.0] | 0.001 |
| pendulum | mixture:stack | 1005 | 1 | [0.3333, 0.3333, 0.3333] | [0.3333, 0.3333, 0.3333] | 0.000 |
| pendulum | mixture | 1005 | 1 | [0.3393, 0.3203, 0.3404] | [0.3333, 0.3333, 0.3333] | 0.026 |
| pendulum_drag | mixture:stack | 1003 | 1 | [0.2559, 0.0, 0.7441] | [0.2559, 0.0, 0.7441] | 0.000 |
| pendulum_drag | mixture | 1003 | 1 | [0.2477, 0.0, 0.7523] | [0.2559, 0.0, 0.7441] | 0.016 |
| pendulum_magnet | mixture:stack | 1001 | 15 | [0.3797, 0.3772, 0.2431] | [0.3797, 0.3772, 0.2431] | 0.000 |
| pendulum_magnet | mixture:stack | 1002 | 63 | [0.0229, 0.0229, 0.9542] | [0.0229, 0.0229, 0.9542] | 0.000 |
| pendulum_magnet | mixture:stack | 1003 | 3 | [0.0, 1.0, 0.0] | [0.0, 1.0, 0.0] | 0.000 |
| pendulum_magnet | mixture:stack | 1005 | 8 | [0.0258, 0.0258, 0.9484] | [0.0258, 0.0258, 0.9484] | 0.000 |
| pendulum_magnet | mixture | 1001 | 15 | [0.3817, 0.361, 0.2573] | [0.3797, 0.3772, 0.2431] | 0.033 |
| pendulum_magnet | mixture | 1002 | 63 | [0.0224, 0.0228, 0.9548] | [0.0229, 0.0229, 0.9542] | 0.001 |
| pendulum_magnet | mixture | 1003 | 3 | [0.0603, 0.9397, 0.0] | [0.0, 1.0, 0.0] | 0.121 |
| pendulum_magnet | mixture | 1005 | 8 | [0.0288, 0.0292, 0.942] | [0.0258, 0.0258, 0.9484] | 0.013 |
| rain_sensor | mixture:stack | 1001 | 563 | [0.0, 0.6654, 0.3346] | [0.0, 0.6654, 0.3346] | 0.000 |
| rain_sensor | mixture:stack | 1002 | 3536 | [0.4648, 0.5352, 0.0] | [0.4648, 0.5352, 0.0] | 0.000 |
| rain_sensor | mixture:stack | 1003 | 1030 | [0.0, 0.6091, 0.3909] | [0.0, 0.6091, 0.3909] | 0.000 |
| rain_sensor | mixture:stack | 1004 | 720 | [0.0235, 0.5019, 0.4746] | [0.0235, 0.5019, 0.4746] | 0.000 |
| rain_sensor | mixture:stack | 1005 | 1047 | [0.1902, 0.5051, 0.3047] | [0.1902, 0.5051, 0.3047] | 0.000 |
| rain_sensor | mixture | 1001 | 563 | [0.0, 0.6698, 0.3302] | [0.0, 0.6654, 0.3346] | 0.009 |
| rain_sensor | mixture | 1002 | 3536 | [0.4633, 0.5366, 0.0001] | [0.4648, 0.5352, 0.0] | 0.003 |
| rain_sensor | mixture | 1003 | 1030 | [0.0, 0.6148, 0.3852] | [0.0, 0.6091, 0.3909] | 0.011 |
| rain_sensor | mixture | 1004 | 720 | [0.025, 0.5049, 0.4701] | [0.0235, 0.5019, 0.4746] | 0.009 |
| rain_sensor | mixture | 1005 | 1047 | [0.186, 0.5158, 0.2983] | [0.1902, 0.5051, 0.3047] | 0.021 |
| real_gas | mixture:stack | 1001 | 212 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| real_gas | mixture:stack | 1002 | 229 | [0.1079, 0.1079, 0.7842] | [0.1079, 0.1079, 0.7842] | 0.000 |
| real_gas | mixture:stack | 1003 | 247 | [0.2436, 0.2436, 0.5127] | [0.2436, 0.2436, 0.5127] | 0.000 |
| real_gas | mixture:stack | 1004 | 205 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| real_gas | mixture:stack | 1005 | 250 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| real_gas | mixture | 1001 | 212 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| real_gas | mixture | 1002 | 229 | [0.1084, 0.1081, 0.7836] | [0.1079, 0.1079, 0.7842] | 0.001 |
| real_gas | mixture | 1003 | 247 | [0.2433, 0.2445, 0.5122] | [0.2436, 0.2436, 0.5127] | 0.002 |
| real_gas | mixture | 1004 | 205 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |
| real_gas | mixture | 1005 | 250 | [0.0, 0.0, 1.0] | [0.0, 0.0, 1.0] | 0.000 |

### Stage-A design and projection share

| task | label | n_units | rank_T | cond_median | cond_max | projection_share |
|---|---|---|---|---|---|---|
| battery_sim | mixture | 59.000 | 2.000 | 43.316 | 52.396 | n/a |
| battery_sim | symres | 59.000 | 1.000 | 42.486 | 47.797 | 0.019 |
| battery_sim | symres:nonet | 59.000 | 1.000 | 42.486 | 47.797 | n/a |
| heat | mixture | 8.000 | 0.000 | 1.008 | 3.504 | n/a |
| heat | symres | 8.000 | 0.000 | 1.003 | 1.008 | 0.073 |
| heat | symres:nonet | 8.000 | 0.000 | 1.003 | 1.008 | n/a |
| heat_exact | mixture | 8.000 | 0.000 | n/a | n/a | n/a |
| heat_exact | symres | 8.000 | 0.000 | n/a | n/a | 0.000 |
| heat_exact | symres:nonet | 8.000 | 0.000 | n/a | n/a | n/a |
| heat_inverse | mixture | 8.000 | 2.000 | 6.435 | 9.608 | n/a |
| heat_inverse | symres | 8.000 | 1.000 | 2.394 | 2.812 | 0.074 |
| heat_inverse | symres:nonet | 8.000 | 1.000 | 2.394 | 2.812 | n/a |
| lotka_volterra | mixture | 80.000 | 1.000 | 5.986 | 6.241 | n/a |
| lotka_volterra | symres | 80.000 | 0.000 | 5.986 | 6.241 | 0.016 |
| lotka_volterra | symres:nonet | 80.000 | 0.000 | 5.986 | 6.241 | n/a |
| oscillator_inverse | mixture | 60.000 | 3.000 | 2.744 | 19.334 | n/a |
| oscillator_inverse | symres | 60.000 | 2.000 | 2.703 | 2.744 | 0.009 |
| oscillator_inverse | symres:nonet | 60.000 | 2.000 | 2.703 | 2.744 | n/a |
| pendulum | mixture | 110.000 | 0.000 | 1.791 | 1.832 | n/a |
| pendulum | symres | 110.000 | 0.000 | 1.791 | 1.832 | 0.009 |
| pendulum | symres:nonet | 110.000 | 0.000 | 1.791 | 1.832 | n/a |
| pendulum_drag | mixture | 116.000 | 1.000 | 1.739 | 1.829 | n/a |
| pendulum_drag | symres | 116.000 | 0.000 | 1.000 | 1.000 | 0.004 |
| pendulum_drag | symres:nonet | 116.000 | 0.000 | 1.000 | 1.000 | n/a |
| pendulum_drag_inverse | mixture | 106.000 | 1.000 | 4.149 | 4.220 | n/a |
| pendulum_drag_inverse | symres | 106.000 | 1.000 | 4.149 | 4.220 | 0.006 |
| pendulum_drag_inverse | symres:nonet | 106.000 | 1.000 | 4.149 | 4.220 | n/a |
| pendulum_magnet | mixture | 109.000 | 0.000 | 6.133 | 6.384 | n/a |
| pendulum_magnet | symres | 109.000 | 0.000 | 6.132 | 6.384 | 0.002 |
| pendulum_magnet | symres:nonet | 109.000 | 0.000 | 6.132 | 6.384 | n/a |
| rain_sensor | mixture | 401.000 | 1.000 | 1.000 | 4.503 | n/a |
| rain_sensor | symres | 401.000 | 0.000 | 9.061 | 20.460 | 0.006 |
| rain_sensor | symres:nonet | 401.000 | 0.000 | 9.061 | 20.460 | n/a |
| real_gas | mixture | 42.000 | 2.000 | 20.241 | 21.133 | n/a |
| real_gas | symres | 42.000 | 0.000 | 28.358 | 683.825 | 0.555 |
| real_gas | symres:nonet | 42.000 | 0.000 | 28.358 | 683.825 | n/a |

### Selection frequency of library terms over datasets

| task | label | term | selected | fits |
|---|---|---|---|---|
| battery_sim | mixture | capacity_next:1-Q | 3 | 5 |
| battery_sim | mixture | capacity_next:1-Q^2 | 3 | 5 |
| battery_sim | mixture | capacity_next:c | 5 | 5 |
| battery_sim | mixture | capacity_next:n | 5 | 5 |
| battery_sim | mixture | capacity_next:n 1-Q | 5 | 5 |
| battery_sim | mixture | capacity_next:n T | 5 | 5 |
| battery_sim | mixture | capacity_next:n c | 5 | 5 |
| battery_sim | symres | capacity_next:1-Q | 4 | 5 |
| battery_sim | symres | capacity_next:1-Q^2 | 4 | 5 |
| battery_sim | symres | capacity_next:c | 4 | 5 |
| battery_sim | symres | capacity_next:c^2 | 1 | 5 |
| battery_sim | symres | capacity_next:n | 5 | 5 |
| battery_sim | symres | capacity_next:n 1-Q | 5 | 5 |
| battery_sim | symres | capacity_next:n T | 5 | 5 |
| battery_sim | symres | capacity_next:n c | 5 | 5 |
| battery_sim | symres:nonet | capacity_next:1-Q | 4 | 5 |
| battery_sim | symres:nonet | capacity_next:1-Q^2 | 4 | 5 |
| battery_sim | symres:nonet | capacity_next:c | 4 | 5 |
| battery_sim | symres:nonet | capacity_next:c^2 | 1 | 5 |
| battery_sim | symres:nonet | capacity_next:n | 5 | 5 |
| battery_sim | symres:nonet | capacity_next:n 1-Q | 5 | 5 |
| battery_sim | symres:nonet | capacity_next:n T | 5 | 5 |
| battery_sim | symres:nonet | capacity_next:n c | 5 | 5 |
| heat | mixture | u:g1 | 5 | 5 |
| heat | mixture | u:g2 | 5 | 5 |
| heat | mixture | u:g3 | 5 | 5 |
| heat | mixture | u:g4 | 5 | 5 |
| heat | mixture | u:g5 | 5 | 5 |
| heat | mixture | u:g6 | 3 | 5 |
| heat | mixture | u:g8 | 1 | 5 |
| heat | mixture | u:g9 | 1 | 5 |
| heat | symres | u:g1 | 5 | 5 |
| heat | symres | u:g2 | 5 | 5 |
| heat | symres | u:g3 | 5 | 5 |
| heat | symres | u:g4 | 5 | 5 |
| heat | symres | u:g5 | 5 | 5 |
| heat | symres | u:g6 | 3 | 5 |
| heat | symres | u:g8 | 1 | 5 |
| heat | symres | u:g9 | 1 | 5 |
| heat | symres:nonet | u:g1 | 5 | 5 |
| heat | symres:nonet | u:g2 | 5 | 5 |
| heat | symres:nonet | u:g3 | 5 | 5 |
| heat | symres:nonet | u:g4 | 5 | 5 |
| heat | symres:nonet | u:g5 | 5 | 5 |
| heat | symres:nonet | u:g6 | 3 | 5 |
| heat | symres:nonet | u:g8 | 1 | 5 |
| heat | symres:nonet | u:g9 | 1 | 5 |
| heat_inverse | mixture | u:g1 | 5 | 5 |
| heat_inverse | mixture | u:g2 | 5 | 5 |
| heat_inverse | mixture | u:g3 | 5 | 5 |
| heat_inverse | mixture | u:g4 | 5 | 5 |
| heat_inverse | mixture | u:g5 | 5 | 5 |
| heat_inverse | mixture | u:g6 | 5 | 5 |
| heat_inverse | mixture | u:g8 | 3 | 5 |
| heat_inverse | symres | u:g1 | 5 | 5 |
| heat_inverse | symres | u:g2 | 5 | 5 |
| heat_inverse | symres | u:g3 | 5 | 5 |
| heat_inverse | symres | u:g4 | 5 | 5 |
| heat_inverse | symres | u:g5 | 5 | 5 |
| heat_inverse | symres | u:g6 | 5 | 5 |
| heat_inverse | symres | u:g8 | 3 | 5 |
| heat_inverse | symres:nonet | u:g1 | 5 | 5 |
| heat_inverse | symres:nonet | u:g2 | 5 | 5 |
| heat_inverse | symres:nonet | u:g3 | 5 | 5 |
| heat_inverse | symres:nonet | u:g4 | 5 | 5 |
| heat_inverse | symres:nonet | u:g5 | 5 | 5 |
| heat_inverse | symres:nonet | u:g6 | 5 | 5 |
| heat_inverse | symres:nonet | u:g8 | 3 | 5 |
| lotka_volterra | mixture | prey:u sin | 5 | 5 |
| lotka_volterra | mixture | prey:u^2 | 2 | 5 |
| lotka_volterra | mixture | prey:u^2 sin | 3 | 5 |
| lotka_volterra | symres | prey:u sin | 5 | 5 |
| lotka_volterra | symres | prey:u^2 | 5 | 5 |
| lotka_volterra | symres | prey:u^2 sin | 3 | 5 |
| lotka_volterra | symres:nonet | prey:u sin | 5 | 5 |
| lotka_volterra | symres:nonet | prey:u^2 | 5 | 5 |
| lotka_volterra | symres:nonet | prey:u^2 sin | 3 | 5 |
| oscillator_inverse | mixture | v:x^3 | 4 | 5 |
| oscillator_inverse | symres | v:x^3 | 5 | 5 |
| oscillator_inverse | symres:nonet | v:x^3 | 5 | 5 |
| pendulum | mixture | omega:omega|omega| | 5 | 5 |
| pendulum | mixture | omega:tanh(omega/0.1) | 3 | 5 |
| pendulum | symres | omega:omega|omega| | 5 | 5 |
| pendulum | symres | omega:tanh(omega/0.1) | 5 | 5 |
| pendulum | symres:nonet | omega:omega|omega| | 5 | 5 |
| pendulum | symres:nonet | omega:tanh(omega/0.1) | 5 | 5 |
| pendulum_drag | mixture | omega:omega|omega| | 5 | 5 |
| pendulum_drag | symres | omega:omega|omega| | 5 | 5 |
| pendulum_drag | symres:nonet | omega:omega|omega| | 5 | 5 |
| pendulum_drag_inverse | mixture | omega:omega|omega| | 5 | 5 |
| pendulum_drag_inverse | symres | omega:omega|omega| | 5 | 5 |
| pendulum_drag_inverse | symres:nonet | omega:omega|omega| | 5 | 5 |
| pendulum_magnet | mixture | omega:sin(2 theta) | 5 | 5 |
| pendulum_magnet | mixture | omega:sin(theta) | 5 | 5 |
| pendulum_magnet | mixture | omega:theta | 5 | 5 |
| pendulum_magnet | symres | omega:sin(2 theta) | 5 | 5 |
| pendulum_magnet | symres | omega:sin(theta) | 3 | 5 |
| pendulum_magnet | symres | omega:theta | 5 | 5 |
| pendulum_magnet | symres:nonet | omega:sin(2 theta) | 5 | 5 |
| pendulum_magnet | symres:nonet | omega:sin(theta) | 3 | 5 |
| pendulum_magnet | symres:nonet | omega:theta | 5 | 5 |
| rain_sensor | mixture | rain_mmh:Abar | 1 | 5 |
| rain_sensor | mixture | rain_mmh:P | 1 | 5 |
| rain_sensor | symres | rain_mmh:Abar | 5 | 5 |
| rain_sensor | symres | rain_mmh:Abar freq/100 | 2 | 5 |
| rain_sensor | symres | rain_mmh:P | 5 | 5 |
| rain_sensor | symres | rain_mmh:P^2 | 2 | 5 |
| rain_sensor | symres | rain_mmh:sqrt(P+1e-3) | 2 | 5 |
| rain_sensor | symres:nonet | rain_mmh:Abar | 5 | 5 |
| rain_sensor | symres:nonet | rain_mmh:Abar freq/100 | 2 | 5 |
| rain_sensor | symres:nonet | rain_mmh:P | 5 | 5 |
| rain_sensor | symres:nonet | rain_mmh:P^2 | 2 | 5 |
| rain_sensor | symres:nonet | rain_mmh:sqrt(P+1e-3) | 2 | 5 |
| real_gas | symres | p:r | 1 | 5 |
| real_gas | symres | p:r^2 | 5 | 5 |
| real_gas | symres | p:r^3 | 2 | 5 |
| real_gas | symres | p:r^4 | 1 | 5 |
| real_gas | symres | p:tau r | 2 | 5 |
| real_gas | symres | p:tau r^2 | 2 | 5 |
| real_gas | symres | p:tau r^3 | 2 | 5 |
| real_gas | symres | p:tau r^4 | 1 | 5 |
| real_gas | symres | p:tau^2 r | 2 | 5 |
| real_gas | symres | p:tau^2 r^2 | 2 | 5 |
| real_gas | symres:nonet | p:r | 1 | 5 |
| real_gas | symres:nonet | p:r^2 | 5 | 5 |
| real_gas | symres:nonet | p:r^3 | 2 | 5 |
| real_gas | symres:nonet | p:r^4 | 1 | 5 |
| real_gas | symres:nonet | p:tau r | 2 | 5 |
| real_gas | symres:nonet | p:tau r^2 | 2 | 5 |
| real_gas | symres:nonet | p:tau r^3 | 2 | 5 |
| real_gas | symres:nonet | p:tau r^4 | 1 | 5 |
| real_gas | symres:nonet | p:tau^2 r | 2 | 5 |
| real_gas | symres:nonet | p:tau^2 r^2 | 2 | 5 |

## Per task, dataset and variant

### battery_sim

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.038 | 0.034 | 0.039 | 0.040 | 0.035 | 0.036 | 0.041 | 0.034 | 0.033 | 0.035 |
| mixture | 0.036 | 0.036 | 0.038 | 0.037 | 0.036 | 0.036 | 0.042 | 0.032 | 0.033 | 0.034 |
| mixture:stack | 0.041 | 0.039 | 0.044 | 0.045 | 0.045 | 0.048 | 0.048 | 0.041 | 0.041 | 0.043 |
| nn | 0.042 | 0.037 | 0.048 | 0.040 | 0.041 | 0.041 | 0.045 | 0.035 | 0.035 | 0.036 |
| physics | 0.105 | 0.104 | 0.102 | 0.104 | 0.103 | 0.094 | 0.091 | 0.080 | 0.070 | 0.099 |
| pinn | 0.048 | 0.038 | 0.045 | 0.040 | 0.043 | 0.041 | 0.044 | 0.036 | 0.036 | 0.038 |
| residual | 0.037 | 0.034 | 0.036 | 0.036 | 0.035 | 0.036 | 0.039 | 0.033 | 0.033 | 0.035 |
| symres | 0.036 | 0.035 | 0.038 | 0.037 | 0.038 | 0.037 | 0.040 | 0.034 | 0.034 | 0.036 |
| symres:nolib | 0.058 | 0.059 | 0.040 | 0.044 | 0.043 | 0.040 | 0.039 | 0.033 | 0.033 | 0.035 |
| symres:nonet | 0.041 | 0.039 | 0.043 | 0.041 | 0.045 | 0.048 | 0.048 | 0.041 | 0.041 | 0.044 |

### heat

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.130 | 0.412 | 0.322 | 0.276 | 0.083 | 0.046 | 0.053 | 0.049 | 0.058 | 0.043 |
| mixture | 0.049 | 0.048 | 0.051 | 0.047 | 0.052 | 0.046 | 0.049 | 0.051 | 0.045 | 0.046 |
| mixture:stack | 0.049 | 0.048 | 0.051 | 0.047 | 0.052 | 0.046 | 0.049 | 0.050 | 0.045 | 0.046 |
| nn | 0.299 | 0.647 | 0.738 | 0.393 | 0.075 | 0.163 | 0.193 | 0.051 | 0.472 | 0.365 |
| physics | 0.443 | 0.442 | 0.443 | 0.442 | 0.443 | 0.214 | 0.213 | 0.122 | 0.045 | 0.119 |
| pinn | 0.350 | 0.331 | 0.299 | 0.297 | 0.318 | 0.161 | 0.177 | 0.060 | 0.227 | 0.092 |
| residual | 0.110 | 0.198 | 0.130 | 0.155 | 0.226 | 0.046 | 0.052 | 0.049 | 0.048 | 0.045 |
| symres | 0.049 | 0.048 | 0.052 | 0.047 | 0.052 | 0.045 | 0.048 | 0.050 | 0.045 | 0.046 |
| symres:nolib | 0.442 | 0.442 | 0.443 | 0.431 | 0.433 | 0.148 | 0.136 | 0.097 | 0.047 | 0.073 |
| symres:nonet | 0.049 | 0.048 | 0.052 | 0.047 | 0.052 | 0.046 | 0.048 | 0.050 | 0.045 | 0.046 |

### heat_exact

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.242 | 0.321 | 0.247 | 0.136 | 0.203 | 0.044 | 0.042 | 0.052 | 0.045 | 0.044 |
| mixture | 0.044 | 0.045 | 0.047 | 0.045 | 0.047 | 0.044 | 0.042 | 0.044 | 0.043 | 0.044 |
| mixture:stack | 0.044 | 0.045 | 0.047 | 0.045 | 0.047 | 0.044 | 0.042 | 0.043 | 0.043 | 0.044 |
| nn | 0.318 | 0.183 | 0.256 | 0.146 | 0.068 | 0.050 | 0.043 | 0.437 | 0.111 | 0.045 |
| physics | 0.044 | 0.045 | 0.047 | 0.045 | 0.047 | 0.044 | 0.042 | 0.043 | 0.043 | 0.044 |
| pinn | 0.049 | 0.050 | 0.061 | 0.047 | 0.048 | 0.055 | 0.042 | 0.355 | 0.049 | 0.044 |
| residual | 0.044 | 0.046 | 0.048 | 0.048 | 0.048 | 0.044 | 0.042 | 0.045 | 0.044 | 0.044 |
| symres | 0.044 | 0.045 | 0.047 | 0.045 | 0.047 | 0.044 | 0.042 | 0.044 | 0.043 | 0.044 |
| symres:nolib | 0.044 | 0.045 | 0.047 | 0.045 | 0.047 | 0.044 | 0.042 | 0.044 | 0.043 | 0.044 |
| symres:nonet | 0.044 | 0.045 | 0.047 | 0.045 | 0.047 | 0.044 | 0.042 | 0.043 | 0.043 | 0.044 |

### heat_inverse

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.300 | 0.185 | 0.264 | 0.676 | 0.198 | 0.049 | 0.050 | 0.051 | 0.054 | 0.050 |
| mixture | 0.048 | 0.050 | 0.049 | 0.049 | 0.046 | 0.045 | 0.044 | 0.043 | 0.045 | 0.044 |
| mixture:stack | 0.048 | 0.050 | 0.049 | 0.049 | 0.046 | 0.045 | 0.045 | 0.043 | 0.045 | 0.045 |
| nn | 0.172 | 0.141 | 0.259 | 0.481 | 0.286 | 0.052 | 0.048 | 0.071 | 0.139 | 0.047 |
| physics | 0.350 | 0.340 | 0.304 | 0.308 | 0.344 | 0.085 | 0.112 | 0.125 | 0.103 | 0.098 |
| pinn | 0.223 | 0.242 | 0.182 | 0.218 | 0.238 | 0.065 | 0.058 | 0.073 | 0.167 | 0.058 |
| residual | 0.141 | 0.123 | 0.165 | 0.119 | 0.147 | 0.047 | 0.044 | 0.048 | 0.069 | 0.044 |
| symres | 0.048 | 0.050 | 0.048 | 0.049 | 0.046 | 0.045 | 0.045 | 0.043 | 0.045 | 0.045 |
| symres:nolib | 0.334 | 0.328 | 0.355 | 0.368 | 0.341 | 0.052 | 0.057 | 0.060 | 0.055 | 0.066 |
| symres:nonet | 0.048 | 0.050 | 0.048 | 0.049 | 0.046 | 0.045 | 0.045 | 0.043 | 0.045 | 0.045 |

### lotka_volterra

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.034 | 0.035 | 0.033 | 0.036 | 0.034 | 0.031 | 0.032 | 0.030 | 0.031 | 0.031 |
| mixture | 0.032 | 0.033 | 0.032 | 0.032 | 0.032 | 0.030 | 0.031 | 0.029 | 0.030 | 0.030 |
| mixture:stack | 0.032 | 0.033 | 0.032 | 0.032 | 0.032 | 0.031 | 0.031 | 0.029 | 0.031 | 0.030 |
| nn | 0.035 | 0.035 | 0.034 | 0.038 | 0.035 | 0.031 | 0.031 | 0.030 | 0.031 | 0.031 |
| physics | 0.131 | 0.133 | 0.127 | 0.132 | 0.126 | 0.112 | 0.110 | 0.108 | 0.110 | 0.109 |
| pinn | 0.035 | 0.035 | 0.034 | 0.037 | 0.036 | 0.031 | 0.032 | 0.030 | 0.031 | 0.031 |
| residual | 0.032 | 0.033 | 0.032 | 0.033 | 0.032 | 0.030 | 0.031 | 0.029 | 0.031 | 0.030 |
| symres | 0.032 | 0.033 | 0.032 | 0.032 | 0.032 | 0.030 | 0.031 | 0.029 | 0.030 | 0.030 |
| symres:libminus | 0.043 | 0.042 | 0.041 | 0.042 | 0.041 | 0.034 | 0.032 | 0.032 | 0.032 | 0.032 |
| symres:nolib | 0.057 | 0.055 | 0.046 | 0.053 | 0.048 | 0.032 | 0.031 | 0.030 | 0.031 | 0.030 |
| symres:nonet | 0.032 | 0.033 | 0.032 | 0.032 | 0.032 | 0.031 | 0.031 | 0.029 | 0.031 | 0.030 |

### oscillator_inverse

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.064 | 0.085 | 0.078 | 0.076 | 0.062 | 0.017 | 0.016 | 0.016 | 0.016 | 0.018 |
| mixture | 0.016 | 0.017 | 0.016 | 0.017 | 0.018 | 0.016 | 0.016 | 0.015 | 0.015 | 0.017 |
| mixture:stack | 0.016 | 0.017 | 0.016 | 0.017 | 0.018 | 0.016 | 0.016 | 0.015 | 0.015 | 0.017 |
| nn | 0.070 | 0.078 | 0.077 | 0.076 | 0.065 | 0.017 | 0.016 | 0.016 | 0.016 | 0.018 |
| physics | 0.142 | 0.167 | 0.159 | 0.158 | 0.155 | 0.030 | 0.023 | 0.026 | 0.030 | 0.025 |
| pinn | 0.064 | 0.070 | 0.070 | 0.072 | 0.068 | 0.017 | 0.016 | 0.016 | 0.016 | 0.018 |
| residual | 0.053 | 0.057 | 0.057 | 0.062 | 0.053 | 0.017 | 0.016 | 0.016 | 0.016 | 0.017 |
| symres | 0.016 | 0.017 | 0.016 | 0.016 | 0.018 | 0.016 | 0.016 | 0.015 | 0.015 | 0.017 |
| symres:libminus | 0.134 | 0.159 | 0.149 | 0.156 | 0.143 | 0.024 | 0.018 | 0.019 | 0.024 | 0.020 |
| symres:nolib | 0.134 | 0.159 | 0.149 | 0.156 | 0.143 | 0.024 | 0.018 | 0.019 | 0.024 | 0.020 |
| symres:nonet | 0.016 | 0.017 | 0.016 | 0.016 | 0.018 | 0.016 | 0.016 | 0.015 | 0.015 | 0.017 |

### pendulum

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.017 | 0.018 | 0.017 | 0.014 | 0.018 | 0.011 | 0.010 | 0.011 | 0.010 | 0.012 |
| mixture | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.010 | 0.009 | 0.009 | 0.008 | 0.010 |
| mixture:stack | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.010 | 0.009 | 0.009 | 0.008 | 0.010 |
| nn | 0.021 | 0.018 | 0.021 | 0.017 | 0.020 | 0.011 | 0.010 | 0.011 | 0.010 | 0.011 |
| physics | 0.109 | 0.109 | 0.107 | 0.106 | 0.114 | 0.052 | 0.056 | 0.053 | 0.045 | 0.053 |
| pinn | 0.021 | 0.018 | 0.022 | 0.022 | 0.021 | 0.011 | 0.010 | 0.011 | 0.010 | 0.011 |
| residual | 0.010 | 0.010 | 0.010 | 0.009 | 0.010 | 0.010 | 0.009 | 0.009 | 0.009 | 0.010 |
| symres | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.010 | 0.009 | 0.009 | 0.008 | 0.010 |
| symres:nolib | 0.014 | 0.016 | 0.011 | 0.011 | 0.017 | 0.010 | 0.009 | 0.009 | 0.009 | 0.010 |
| symres:nonet | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.010 | 0.009 | 0.009 | 0.008 | 0.010 |

### pendulum_drag

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.015 | 0.019 | 0.017 | 0.016 | 0.015 | 0.011 | 0.010 | 0.010 | 0.011 | 0.010 |
| mixture | 0.009 | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 | 0.009 |
| mixture:stack | 0.009 | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 | 0.009 |
| nn | 0.015 | 0.025 | 0.019 | 0.020 | 0.017 | 0.011 | 0.010 | 0.011 | 0.011 | 0.010 |
| physics | 0.110 | 0.110 | 0.111 | 0.108 | 0.100 | 0.050 | 0.041 | 0.046 | 0.049 | 0.054 |
| pinn | 0.016 | 0.024 | 0.020 | 0.017 | 0.016 | 0.011 | 0.010 | 0.011 | 0.011 | 0.010 |
| residual | 0.010 | 0.010 | 0.011 | 0.010 | 0.009 | 0.010 | 0.009 | 0.009 | 0.010 | 0.009 |
| symres | 0.009 | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 | 0.009 |
| symres:libminus | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.009 | 0.010 | 0.010 | 0.009 |
| symres:nolib | 0.011 | 0.012 | 0.014 | 0.014 | 0.012 | 0.010 | 0.009 | 0.010 | 0.010 | 0.009 |
| symres:nonet | 0.009 | 0.009 | 0.009 | 0.009 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 | 0.009 |

### pendulum_drag_inverse

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.014 | 0.014 | 0.014 | 0.015 | 0.012 | 0.009 | 0.010 | 0.010 | 0.010 | 0.009 |
| mixture | 0.008 | 0.009 | 0.009 | 0.009 | 0.008 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 |
| mixture:stack | 0.008 | 0.009 | 0.009 | 0.009 | 0.008 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 |
| nn | 0.013 | 0.024 | 0.019 | 0.020 | 0.018 | 0.010 | 0.011 | 0.011 | 0.012 | 0.010 |
| physics | 0.034 | 0.038 | 0.036 | 0.040 | 0.039 | 0.021 | 0.024 | 0.023 | 0.026 | 0.022 |
| pinn | 0.017 | 0.017 | 0.015 | 0.016 | 0.016 | 0.010 | 0.010 | 0.011 | 0.010 | 0.010 |
| residual | 0.009 | 0.009 | 0.009 | 0.010 | 0.009 | 0.009 | 0.009 | 0.009 | 0.009 | 0.009 |
| symres | 0.008 | 0.009 | 0.009 | 0.009 | 0.008 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 |
| symres:libminus | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.009 | 0.009 | 0.010 | 0.010 | 0.009 |
| symres:nolib | 0.018 | 0.026 | 0.023 | 0.021 | 0.020 | 0.011 | 0.014 | 0.013 | 0.015 | 0.013 |
| symres:nonet | 0.008 | 0.009 | 0.009 | 0.009 | 0.008 | 0.008 | 0.009 | 0.009 | 0.009 | 0.009 |

### pendulum_magnet

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.006 | 0.007 | 0.007 | 0.006 | 0.008 | 0.005 | 0.006 | 0.006 | 0.005 | 0.006 |
| mixture | 0.006 | 0.007 | 0.006 | 0.006 | 0.006 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| mixture:stack | 0.010 | 0.011 | 0.010 | 0.010 | 0.010 | 0.012 | 0.012 | 0.012 | 0.012 | 0.012 |
| nn | 0.013 | 0.011 | 0.012 | 0.012 | 0.013 | 0.007 | 0.007 | 0.007 | 0.007 | 0.007 |
| physics | 0.011 | 0.011 | 0.011 | 0.011 | 0.011 | 0.016 | 0.015 | 0.015 | 0.015 | 0.015 |
| pinn | 0.011 | 0.011 | 0.011 | 0.012 | 0.013 | 0.007 | 0.006 | 0.007 | 0.007 | 0.007 |
| residual | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| symres | 0.008 | 0.008 | 0.007 | 0.007 | 0.008 | 0.006 | 0.007 | 0.005 | 0.006 | 0.006 |
| symres:nolib | 0.006 | 0.007 | 0.006 | 0.006 | 0.006 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| symres:nonet | 0.010 | 0.011 | 0.010 | 0.010 | 0.010 | 0.012 | 0.012 | 0.012 | 0.012 | 0.012 |

### rain_sensor

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.418 | 0.468 | 0.383 | 0.657 | 0.528 | 0.226 | 0.169 | 0.174 | 0.181 | 0.263 |
| mixture | 0.522 | 0.256 | 1.662 | 0.842 | 0.597 | 0.217 | 0.182 | 0.170 | 0.194 | 0.213 |
| mixture:stack | 0.381 | 0.251 | 0.380 | 0.407 | 0.643 | 0.324 | 0.276 | 0.259 | 0.261 | 0.334 |
| nn | 0.558 | 0.632 | 0.912 | 0.747 | 3.923 | 0.237 | 0.202 | 0.168 | 0.206 | 0.243 |
| physics | 0.275 | 0.422 | 0.332 | 0.380 | 0.280 | 1.912 | 0.992 | 1.126 | 1.200 | 1.832 |
| pinn | 0.435 | 0.772 | 0.525 | 0.703 | 1.306 | 0.229 | 0.206 | 0.206 | 0.192 | 0.245 |
| residual | 0.186 | 0.575 | 1.009 | 0.926 | 0.994 | 0.242 | 0.182 | 0.173 | 0.185 | 0.243 |
| symres | 0.940 | 0.810 | 0.910 | 0.823 | 1.178 | 0.303 | 0.243 | 0.212 | 0.252 | 0.271 |
| symres:nolib | 0.341 | 0.365 | 0.437 | 0.181 | 0.818 | 0.235 | 0.202 | 0.164 | 0.253 | 0.243 |
| symres:nonet | 1.100 | 0.805 | 0.952 | 0.724 | 1.148 | 0.453 | 0.315 | 0.303 | 0.325 | 0.378 |

### real_gas

| label | ood d1001 | ood d1002 | ood d1003 | ood d1004 | ood d1005 | test d1001 | test d1002 | test d1003 | test d1004 | test d1005 |
|---|---|---|---|---|---|---|---|---|---|---|
| gated | 0.062 | 0.089 | 0.055 | 0.054 | 0.045 | 0.007 | 0.006 | 0.005 | 0.006 | 0.005 |
| mixture | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.006 | 0.006 | 0.005 | 0.006 | 0.004 |
| mixture:stack | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.006 | 0.006 | 0.005 | 0.006 | 0.004 |
| nn | 0.081 | 0.091 | 0.065 | 0.066 | 0.039 | 0.007 | 0.006 | 0.005 | 0.006 | 0.004 |
| physics | 0.959 | 0.948 | 0.963 | 0.910 | 0.840 | 0.246 | 0.235 | 0.233 | 0.253 | 0.219 |
| pinn | 0.073 | 0.107 | 0.064 | 0.072 | 0.044 | 0.007 | 0.005 | 0.005 | 0.006 | 0.004 |
| residual | 0.077 | 0.072 | 0.071 | 0.079 | 0.061 | 0.007 | 0.006 | 0.005 | 0.006 | 0.004 |
| symres | 0.014 | 0.023 | 0.012 | 0.020 | 0.017 | 0.006 | 0.006 | 0.005 | 0.006 | 0.004 |
| symres:libminus | 0.201 | 0.205 | 0.209 | 0.203 | 0.219 | 0.007 | 0.005 | 0.005 | 0.006 | 0.004 |
| symres:nolib | 0.926 | 0.914 | 0.932 | 0.866 | 0.811 | 0.007 | 0.005 | 0.005 | 0.006 | 0.005 |
| symres:nonet | 0.014 | 0.023 | 0.012 | 0.020 | 0.017 | 0.006 | 0.006 | 0.005 | 0.006 | 0.004 |

All Section 8 columns per fit are in `results/v2_confirm/confirm_per_dataset.csv`.


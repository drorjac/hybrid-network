# V2 development results

Development evidence (protocol Section 1): data seed 0, the existing splits. These runs debug the models and check mechanisms; they confirm nothing.

## Mean NRMSE over seeds, test

| task | gated | mixture | mixture:convex | mixture:local | mixture:nosym | mixture:stack | nn | physics | pinn@0.01 | pinn@0.1 | pinn@1 | pinn@10 | residual | symres | symres:dense | symres:joint | symres:joint-noortho | symres:libminus | symres:nolib | symres:nonet | symres:noortho | symres:noshrink | symres:nosupport | v1:gated | v1:nn | v1:physics | v1:residual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| battery_sim | n/a | 0.033 | 0.035 | n/a | n/a | 0.042 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.035 | n/a | n/a | n/a | n/a | 0.033 | 0.042 | n/a | n/a | n/a | 0.033 | 0.037 | 0.086 | 0.034 |
| cml_openmesh | n/a | 0.338 | 0.366 | n/a | n/a | 0.418 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.343 | n/a | n/a | n/a | n/a | 0.335 | 0.433 | n/a | n/a | n/a | 0.329 | 0.337 | 0.475 | 0.352 |
| cml_openmrg | n/a | 0.293 | 0.373 | n/a | n/a | 0.433 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.319 | n/a | n/a | n/a | n/a | 0.881 | 0.430 | n/a | n/a | n/a | 0.326 | 0.327 | 3.721 | 0.378 |
| heat | n/a | 0.050 | 0.050 | n/a | n/a | 0.050 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.050 | n/a | n/a | n/a | n/a | 0.050 | 0.050 | n/a | n/a | n/a | 0.051 | 0.058 | 0.131 | 0.050 |
| heat_exact | n/a | 0.048 | 0.048 | 0.048 | 0.048 | 0.048 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.048 | 0.048 | n/a | n/a | 0.048 | 0.048 | 0.048 | 0.048 | 0.049 | 0.048 | 0.049 | 0.060 | 0.048 | 0.049 |
| heat_inverse | n/a | 0.050 | 0.050 | n/a | n/a | 0.051 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.050 | n/a | n/a | n/a | n/a | 0.056 | 0.050 | n/a | n/a | n/a | 0.052 | 0.058 | 0.115 | 0.052 |
| lotka_volterra | n/a | 0.030 | 0.030 | n/a | n/a | 0.030 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.030 | n/a | n/a | n/a | n/a | 0.031 | 0.030 | n/a | n/a | n/a | 0.031 | 0.031 | 0.112 | 0.030 |
| nasa_battery | n/a | 0.089 | 0.107 | n/a | n/a | 0.110 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.090 | n/a | n/a | n/a | n/a | 0.107 | 0.110 | n/a | n/a | n/a | 0.088 | 0.094 | 0.174 | 0.106 |
| oscillator_inverse | n/a | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.015 | 0.015 | 0.015 | 0.015 | 0.023 | 0.023 | 0.015 | 0.015 | 0.015 | 0.015 | 0.016 | 0.015 | 0.031 | 0.015 |
| pendulum | n/a | 0.009 | 0.009 | n/a | n/a | 0.009 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.009 | n/a | n/a | n/a | n/a | 0.009 | 0.009 | n/a | n/a | n/a | 0.010 | 0.010 | 0.046 | 0.009 |
| pendulum_drag | 0.010 | 0.009 | 0.009 | n/a | n/a | 0.009 | 0.010 | 0.044 | 0.010 | 0.011 | 0.021 | 0.036 | 0.009 | 0.009 | n/a | n/a | n/a | n/a | 0.009 | 0.009 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pendulum_drag_inverse | 0.009 | 0.009 | 0.009 | n/a | n/a | 0.009 | 0.010 | 0.022 | 0.010 | 0.010 | 0.014 | 0.020 | 0.009 | 0.009 | n/a | n/a | n/a | n/a | 0.012 | 0.009 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pendulum_magnet | 0.006 | 0.005 | 0.008 | n/a | n/a | 0.012 | 0.007 | 0.015 | 0.007 | 0.007 | 0.013 | 0.017 | 0.005 | 0.006 | n/a | n/a | n/a | n/a | 0.005 | 0.012 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| rain_sensor | n/a | 0.218 | 0.218 | n/a | n/a | 0.254 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.237 | n/a | n/a | n/a | n/a | 0.202 | 0.300 | n/a | n/a | n/a | 0.194 | 0.212 | 1.117 | 0.210 |
| real_gas | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.247 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | n/a | n/a | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | n/a | n/a | n/a | n/a |
| solar_surfrad | n/a | 0.600 | 0.604 | n/a | n/a | 0.630 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.603 | n/a | n/a | n/a | n/a | 0.601 | 0.632 | n/a | n/a | n/a | 0.606 | 0.604 | 0.826 | 0.604 |

## Mean NRMSE over seeds, ood

| task | gated | mixture | mixture:convex | mixture:local | mixture:nosym | mixture:stack | nn | physics | pinn@0.01 | pinn@0.1 | pinn@1 | pinn@10 | residual | symres | symres:dense | symres:joint | symres:joint-noortho | symres:libminus | symres:nolib | symres:nonet | symres:noortho | symres:noshrink | symres:nosupport | v1:gated | v1:nn | v1:physics | v1:residual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| battery_sim | n/a | 0.036 | 0.037 | n/a | n/a | 0.040 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.037 | n/a | n/a | n/a | n/a | 0.047 | 0.040 | n/a | n/a | n/a | 0.036 | 0.042 | 0.104 | 0.034 |
| cml_openmesh | n/a | 0.438 | 0.595 | n/a | n/a | 0.457 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.514 | n/a | n/a | n/a | n/a | 0.499 | 0.505 | n/a | n/a | n/a | 0.505 | 0.525 | 0.462 | 0.558 |
| cml_openmrg | n/a | 0.607 | 0.706 | n/a | n/a | 0.857 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.632 | n/a | n/a | n/a | n/a | 1.230 | 0.796 | n/a | n/a | n/a | 0.552 | 0.551 | 3.518 | 0.999 |
| heat | n/a | 0.048 | 0.048 | n/a | n/a | 0.048 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.048 | n/a | n/a | n/a | n/a | 0.428 | 0.048 | n/a | n/a | n/a | 0.219 | 0.245 | 0.442 | 0.149 |
| heat_exact | n/a | 0.045 | 0.045 | 0.045 | 0.045 | 0.045 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.045 | 0.046 | n/a | n/a | 0.045 | 0.045 | 0.045 | 0.045 | 0.045 | 0.045 | 0.128 | 0.338 | 0.045 | 0.046 |
| heat_inverse | n/a | 0.049 | 0.049 | n/a | n/a | 0.049 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.048 | n/a | n/a | n/a | n/a | 0.355 | 0.048 | n/a | n/a | n/a | 0.209 | 0.245 | 0.334 | 0.117 |
| lotka_volterra | n/a | 0.031 | 0.031 | n/a | n/a | 0.031 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.031 | n/a | n/a | n/a | n/a | 0.045 | 0.031 | n/a | n/a | n/a | 0.033 | 0.033 | 0.126 | 0.031 |
| nasa_battery | n/a | 0.157 | 0.139 | n/a | n/a | 0.151 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.146 | n/a | n/a | n/a | n/a | 0.158 | 0.151 | n/a | n/a | n/a | 0.177 | 0.189 | 0.236 | 0.138 |
| oscillator_inverse | n/a | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.015 | 0.017 | 0.015 | 0.015 | 0.141 | 0.141 | 0.015 | 0.015 | 0.015 | 0.015 | 0.075 | 0.067 | 0.150 | 0.053 |
| pendulum | n/a | 0.009 | 0.009 | n/a | n/a | 0.009 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.009 | n/a | n/a | n/a | n/a | 0.013 | 0.009 | n/a | n/a | n/a | 0.017 | 0.020 | 0.107 | 0.010 |
| pendulum_drag | 0.017 | 0.008 | 0.008 | n/a | n/a | 0.008 | 0.023 | 0.106 | 0.020 | 0.021 | 0.047 | 0.084 | 0.010 | 0.008 | n/a | n/a | n/a | n/a | 0.013 | 0.008 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pendulum_drag_inverse | 0.014 | 0.008 | 0.008 | n/a | n/a | 0.008 | 0.023 | 0.037 | 0.020 | 0.020 | 0.029 | 0.035 | 0.010 | 0.008 | n/a | n/a | n/a | n/a | 0.022 | 0.008 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pendulum_magnet | 0.008 | 0.006 | 0.009 | n/a | n/a | 0.011 | 0.013 | 0.011 | 0.012 | 0.013 | 0.019 | 0.023 | 0.005 | 0.008 | n/a | n/a | n/a | n/a | 0.006 | 0.011 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| rain_sensor | n/a | 0.452 | 0.350 | n/a | n/a | 0.393 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.531 | n/a | n/a | n/a | n/a | 0.541 | 0.545 | n/a | n/a | n/a | 0.488 | 0.552 | 0.339 | 0.355 |
| real_gas | 0.071 | 0.012 | 0.012 | 0.026 | 0.010 | 0.012 | 0.086 | 0.995 | 0.087 | 0.081 | 0.091 | 0.118 | 0.091 | 0.052 | 0.028 | n/a | n/a | 0.201 | 0.964 | 0.052 | 0.052 | 0.052 | 0.052 | n/a | n/a | n/a | n/a |
| solar_surfrad | n/a | 0.301 | 0.300 | n/a | n/a | 0.305 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.302 | n/a | n/a | n/a | n/a | 0.338 | 0.309 | n/a | n/a | n/a | 0.313 | 0.316 | 0.494 | 0.312 |

## Recovery

| task | variant | sym_f1 | sym_exact | sym_coef_err | sym_n_terms |
|---|---|---|---|---|---|
| lotka_volterra | mixture | 0.800 | 0.000 | 0.164 | 2.000 |
| lotka_volterra | mixture:convex | 0.800 | 0.000 | 0.164 | 2.000 |
| lotka_volterra | mixture:stack | 0.800 | 0.000 | 0.164 | 2.000 |
| lotka_volterra | symres | 1.000 | 1.000 | 0.006 | 3.000 |
| lotka_volterra | symres:nolib | 0.000 | 0.000 | 1.000 | 0.000 |
| lotka_volterra | symres:nonet | 1.000 | 1.000 | 0.006 | 3.000 |
| oscillator_inverse | mixture | 0.000 | 0.000 | 1.000 | 0.000 |
| oscillator_inverse | mixture:convex | 0.000 | 0.000 | 1.000 | 0.000 |
| oscillator_inverse | mixture:local | 0.000 | 0.000 | 1.000 | 0.000 |
| oscillator_inverse | mixture:nosym | 0.000 | 0.000 | 1.000 | 0.000 |
| oscillator_inverse | mixture:stack | 0.000 | 0.000 | 1.000 | 0.000 |
| oscillator_inverse | symres | 1.000 | 1.000 | 0.006 | 1.000 |
| oscillator_inverse | symres:dense | 0.250 | 0.000 | 0.051 | 7.000 |
| oscillator_inverse | symres:joint | 1.000 | 1.000 | 0.006 | 1.000 |
| oscillator_inverse | symres:joint-noortho | 1.000 | 1.000 | 0.006 | 1.000 |
| oscillator_inverse | symres:libminus | 0.000 | 0.000 | 1.000 | 0.000 |
| oscillator_inverse | symres:nolib | 0.000 | 0.000 | 1.000 | 0.000 |
| oscillator_inverse | symres:nonet | 1.000 | 1.000 | 0.006 | 1.000 |
| oscillator_inverse | symres:noortho | 1.000 | 1.000 | 0.006 | 1.000 |
| oscillator_inverse | symres:noshrink | 1.000 | 1.000 | 0.006 | 1.000 |
| oscillator_inverse | symres:nosupport | 1.000 | 1.000 | 0.006 | 1.000 |
| pendulum_drag | mixture | 0.750 | 0.500 | 9.424 | 2.000 |
| pendulum_drag | mixture:convex | 0.750 | 0.500 | 9.424 | 2.000 |
| pendulum_drag | mixture:stack | 0.750 | 0.500 | 9.424 | 2.000 |
| pendulum_drag | symres | 1.000 | 1.000 | 0.000 | 1.000 |
| pendulum_drag | symres:nolib | 0.000 | 0.000 | 1.000 | 0.000 |
| pendulum_drag | symres:nonet | 1.000 | 1.000 | 0.000 | 1.000 |
| pendulum_drag_inverse | mixture | 0.750 | 0.500 | 9.424 | 2.000 |
| pendulum_drag_inverse | mixture:convex | 0.750 | 0.500 | 9.424 | 2.000 |
| pendulum_drag_inverse | mixture:stack | 0.750 | 0.500 | 9.424 | 2.000 |
| pendulum_drag_inverse | symres | 1.000 | 1.000 | 0.001 | 1.000 |
| pendulum_drag_inverse | symres:nolib | 0.000 | 0.000 | 1.000 | 0.000 |
| pendulum_drag_inverse | symres:nonet | 1.000 | 1.000 | 0.001 | 1.000 |
| real_gas | mixture | 0.000 | 0.000 | 1.000 | 0.000 |
| real_gas | mixture:convex | 0.000 | 0.000 | 1.000 | 0.000 |
| real_gas | mixture:local | 0.000 | 0.000 | 1.000 | 0.000 |
| real_gas | mixture:nosym | 0.000 | 0.000 | 1.000 | 0.000 |
| real_gas | mixture:stack | 0.000 | 0.000 | 1.000 | 0.000 |
| real_gas | symres | 0.500 | 0.000 | 0.680 | 5.000 |
| real_gas | symres:dense | 0.462 | 0.000 | 0.779 | 10.000 |
| real_gas | symres:libminus | 0.000 | 0.000 | 1.457 | 5.000 |
| real_gas | symres:nolib | 0.000 | 0.000 | 1.000 | 0.000 |
| real_gas | symres:nonet | 0.500 | 0.000 | 0.680 | 5.000 |
| real_gas | symres:noortho | 0.500 | 0.000 | 0.680 | 5.000 |
| real_gas | symres:noshrink | 0.500 | 0.000 | 0.680 | 5.000 |
| real_gas | symres:nosupport | 0.500 | 0.000 | 0.680 | 5.000 |

## Development hypotheses D1 to D7

| check | value | pass |
|---|---|---|
| D1 | 1.000 | True |
| D2 | 1.000 | True |
| D3 | 1.000 | True |
| D4 | 1.567 | False |
| D5 | 1.084 | True |
| D6 | 0.863 | True |
| D7 | 1.000 | True |

## Failed fits

| variant | sum | count |
|---|---|---|
| gated | 0 | 44 |
| mixture | 0 | 32 |
| mixture:convex | 0 | 32 |
| mixture:local | 0 | 9 |
| mixture:nosym | 0 | 9 |
| mixture:stack | 0 | 32 |
| nn | 0 | 44 |
| physics | 0 | 44 |
| pinn@0.01 | 0 | 12 |
| pinn@0.1 | 0 | 12 |
| pinn@1 | 0 | 12 |
| pinn@10 | 0 | 12 |
| residual | 0 | 44 |
| symres | 0 | 96 |
| symres:dense | 0 | 9 |
| symres:joint | 0 | 3 |
| symres:joint-noortho | 0 | 3 |
| symres:libminus | 0 | 9 |
| symres:nolib | 0 | 32 |
| symres:nonet | 0 | 32 |
| symres:noortho | 0 | 9 |
| symres:noshrink | 0 | 9 |
| symres:nosupport | 0 | 9 |


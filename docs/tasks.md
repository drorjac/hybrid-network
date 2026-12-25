# Tasks and data

Every task has a regime where its prior holds and one where it does not, labelled per sample, and an out-of-distribution (OOD) split. Sizes are the number of samples in train / val / test / OOD.

## Simulated, truth known

| task | prior | where it breaks | OOD split | n (train/val/test/ood) |
|---|---|---|---|---|
| `battery_sim` | Square-root SEI fade with Arrhenius temperature factor, rate learnable. | After the knee (lithium plating), earlier for cold cells and high C-rates. | Cells at 10 C and 50 C (training: 15-45 C). | 9922/2220/2027/3361 |
| `heat` | Pure diffusion, analytic solution, D known. | Near the heater once it is on (t >= 0.3), and everywhere its heat diffuses to. | Times t >= 0.6, beyond the training window. | 1296/304/320/1296 |
| `heat_inverse` | Pure diffusion with a learnable D. | Near the heater once it is on (t >= 0.3), and everywhere its heat diffuses to. | Times t >= 0.6, beyond the training window. | 1296/304/320/1296 |
| `heat_exact` | Pure diffusion, analytic solution, D known (exact here). | Nowhere: this is the control where the prior is right. | Times t >= 0.6, beyond the training window. | 1296/304/320/1296 |
| `lotka_volterra` | Classic Lotka-Volterra with the true rates. | Abundant prey (u > 3), where the logistic limit acts. | Trajectories started from prey 6-10 (training: 0.5-6). | 5920/1280/1200/7600 |
| `oscillator_inverse` | Linear damped oscillator, zeta and omega learnable. | Large displacement (|x| > 0.4), where the cubic spring acts. | Trajectories with initial amplitude 1.2-2 (training: 0.1-1.2). | 4400/960/880/5760 |
| `pendulum` | Driven pendulum with linear damping only. | Fast swings (|omega| > 1 rad/s), where quadratic drag dominates. | Trajectories with drive amplitude 1.3-2.0 (training: 0-1.3). | 12240/2640/2520/11400 |
| `rain_sensor` | Inverse ITU-R P.838-3 power law, minute by minute. | Light rain and dry spells (R < 2 mm/h), where the wet antenna and noise dominate. | Links at 50-80 GHz (training: 15-40 GHz). | 38282/7720/8298/20101 |

## Real data

| task | prior | where it breaks | OOD split | n (train/val/test/ood) |
|---|---|---|---|---|
| `cml_openmesh` | Inverse ITU-R P.838-3 power law with a noise dead zone. | Light rain and dry bins (R < 2 mm/h): wet antennas, baseline wander, dead zone. | A quarter of the links, never seen in training. | 24024/5118/4472/5701 |
| `cml_openmrg` | Inverse ITU-R P.838-3 power law with a noise dead zone. | Light rain and dry bins (R < 2 mm/h): wet antennas, baseline wander, dead zone. | A quarter of the links, never seen in training. | 81222/16659/17113/38323 |
| `nasa_battery` | Exponential capacity fade, rate learnable. | Horizons containing a rest of more than 12 h, after which capacity regenerates. | Cell B0018, held out (different schedule). | 325/68/66/117 |
| `solar_surfrad` | Haurwitz clear-sky irradiance, two learnable constants. | Cloudy hours (clear-sky index at the target below 0.85). | November-February (training: April-September). | 11263/2403/2452/6590 |

## Sources of the real data

Nothing is stored in the repository. `gatedphys download <name>` fetches the files under `$GATEDPHYS_DATA` (default `~/data/gatedphys`).

| dataset | task | source | license | download size |
|---|---|---|---|---|
| NASA PCoE Li-ion battery aging, cells B0005, B0006, B0007, B0018 | `nasa_battery` | B. Saha and K. Goebel (2007), NASA Ames Prognostics Data Repository. The official S3 link returned 403 on 2026-12-19; the files are fetched from a public GitHub copy pinned to one commit (see `gatedphys/datasets.py`). | US government work, public domain | 56 MB |
| NOAA GML SURFRAD, Table Mountain (Boulder, CO), 1-min, 2019-2020 | `solar_surfrad` | https://gml.noaa.gov/aftp/data/radiation/surfrad/Boulder_CO/ | US government work, public domain | 246 MB (731 daily files) |
| OpenMesh NYC links v1 with PWS and ASOS gauges | `cml_openmesh` | Zenodo 10.5281/zenodo.15287692; reader and gauge scripts at github.com/drorjac/OpenMesh | CC BY 4.0 | 14 MB archive, 15 MB derived |
| OpenMRG Gothenburg links and city gauges, JJA 2015 | `cml_openmrg` | Andersson et al., Zenodo 10.5281/zenodo.6673750 | CC BY-SA 4.0 | 73 MB derived |

The CML tasks read the common format built by `examples/cml_icassp` (`make build`) from `$CML_DATA_ROOT`. Derived arrays are cached in `$GATEDPHYS_CACHE` (default `~/.cache/gatedphys`).

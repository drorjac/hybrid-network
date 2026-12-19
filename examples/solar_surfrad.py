"""Measured solar irradiance one hour ahead (NOAA SURFRAD). Needs `gatedphys download surfrad`.

Run: python examples/solar_surfrad.py
"""

import gatedphys as gp

task = gp.tasks.get("solar_surfrad")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
if not task.available():
    raise SystemExit("data missing: run `gatedphys download surfrad`")
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

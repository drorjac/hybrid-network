"""Real Li-ion capacity (NASA PCoE). Needs `gatedphys download nasa_battery`.

Run: python examples/nasa_battery.py
"""

import gatedphys as gp

task = gp.tasks.get("nasa_battery")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
if not task.available():
    raise SystemExit("data missing: run `gatedphys download nasa_battery`")
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

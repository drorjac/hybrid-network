"""Control for the heat task: with exact physics the PINN extrapolates in time.

Run: python examples/heat_exact.py
"""

import gatedphys as gp

task = gp.tasks.get("heat_exact")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

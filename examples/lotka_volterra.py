"""Predator-prey with an unmodelled carrying capacity and seasons.

Run: python examples/lotka_volterra.py
"""

import gatedphys as gp

task = gp.tasks.get("lotka_volterra")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

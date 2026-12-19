"""Inverse problem: learn the diffusivity D of the heat equation from sensors.

Run: python examples/heat_inverse.py
"""

import gatedphys as gp

task = gp.tasks.get("heat_inverse")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

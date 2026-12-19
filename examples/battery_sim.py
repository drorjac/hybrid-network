"""Simulated battery fade with a knee the SEI law does not know.

Run: python examples/battery_sim.py
"""

import gatedphys as gp

task = gp.tasks.get("battery_sim")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

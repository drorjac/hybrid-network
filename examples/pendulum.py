"""Driven pendulum with unmodelled drag: which model handles fast swings?

Run: python examples/pendulum.py
"""

import gatedphys as gp

task = gp.tasks.get("pendulum")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

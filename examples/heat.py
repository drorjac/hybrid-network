"""Heat equation with an unmodelled heater: the PINN trusts the wrong PDE.

Run: python examples/heat.py
"""

import gatedphys as gp

task = gp.tasks.get("heat")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

"""Inverse problem: recover zeta and omega of an oscillator with hidden cubic stiffness.

Run: python examples/oscillator_inverse.py
"""

import gatedphys as gp

task = gp.tasks.get("oscillator_inverse")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print("true parameters:", task.true_parameters)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

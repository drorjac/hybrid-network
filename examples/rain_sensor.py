"""Rain from simulated microwave links: power law vs wet antenna and noise.

Run: python examples/rain_sensor.py
"""

import gatedphys as gp

task = gp.tasks.get("rain_sensor")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

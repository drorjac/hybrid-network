"""Rain from real OpenMRG links. Needs the dataset built by examples/cml_icassp.

Run: python examples/cml_openmrg.py
"""

import gatedphys as gp

task = gp.tasks.get("cml_openmrg")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
if not task.available():
    raise SystemExit("data missing: build it with examples/cml_icassp (make build)")
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

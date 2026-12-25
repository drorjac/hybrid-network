"""Rain from real OpenMesh links. Needs the dataset built by examples/cml_icassp.

Run: python examples/cml_openmesh.py
"""

import gatedphys as gp

task = gp.tasks.get("cml_openmesh")
print(task.summary)
print("prior:", task.prior, "| breaks:", task.breaks, "| OOD:", task.ood)
if not task.available():
    raise SystemExit("data missing: build it with examples/cml_icassp (make build)")
print(gp.compare(task, seeds=(0, 1, 2)).to_string())

"""Run the whole worst-case analysis of the cml_openmrg task.

    python -m worst_case_robustness.run_all            # quick check (~3 min): 1 seed, 40 epochs
    python -m worst_case_robustness.run_all --full     # the reported run (~1 h on 8 cores): 3 seeds, 200 epochs

Order: evasion, extraction, poisoning. Results in worst_case_robustness/results/ (suffix _quick for the check).
Needs the cml_openmrg data (gatedphys: examples/cml_icassp, then the cache in ~/.cache/gatedphys).
"""
import sys
import time

from worst_case_robustness import common as C
from worst_case_robustness import evasion, extraction, poisoning

if __name__ == "__main__":
    quick = "--full" not in sys.argv[1:]
    t = time.time()
    C.log("--- evasion"); evasion.run(quick)
    C.log("--- extraction"); extraction.run(quick)
    C.log("--- poisoning"); poisoning.run(quick)
    C.log(f"all done in {(time.time() - t) / 60:.1f} min")

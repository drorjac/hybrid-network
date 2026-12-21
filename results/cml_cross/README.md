# Three-branch rain hybrids across regions (exploratory)

Produced by `examples/cml_cross_region.py` (3 seeds, 95 fits, 5.4 min on 7 workers). This experiment is outside the v2 protocol. Branches: the inverse ITU power law (PL), the same law after a learned wet-antenna offset A_w (WA), and an MLP (NN). Gates: an MLP of the inputs and the branch outputs (`gate:mlp`), an MLP of the branch outputs only (`gate:preds`), a GRU over the 30-min attenuation window (`gate:gru`), and three learned constants (`gate:global`).

Each dataset contributes at most 20,000 training samples, 4,000 validation samples and 10,000 test samples. The held-out dataset in `lodo` is scored on up to 20,000 samples from all its links and days. NRMSE is RMSE over the standard deviation of the evaluated targets.

The references differ between datasets. OpenMRG and OpenMesh use gauges, and OpenRainER uses gauge-adjusted radar along the path. Bins are 10 min on OpenMRG and 15 min on the other two. Part of the cross-region error is therefore a change of reference, not only a change of climate or hardware.

`runs.csv` has one row per fit and evaluated set.

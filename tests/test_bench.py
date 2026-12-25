import functools

import pandas as pd

import gatedphys as gp
from gatedphys.bench import report, runner
from gatedphys.tasks import base


def test_runner_and_report(tmp_path, line_task, monkeypatch):
    monkeypatch.setitem(base._REGISTRY, "test_line", type(line_task))
    monkeypatch.setattr(runner, "TrainConfig", functools.partial(gp.TrainConfig, max_epochs=5))
    jobs = [
        runner.Job("test_line", v, s)
        for v in ("physics", "nn", "residual", "gated", "pinn@0.1")
        for s in (0, 1)
    ]
    jobs += [runner.Job("test_line", "gated", 0, 0.5)]
    for j in jobs:
        runs, regimes = runner.run_job(j, str(tmp_path))
        pd.DataFrame(runs).reindex(columns=runner.RUN_COLS).to_csv(
            tmp_path / "runs.csv", mode="a", header=not (tmp_path / "runs.csv").exists(), index=False
        )
        pd.DataFrame(regimes).reindex(columns=runner.REGIME_COLS).to_csv(
            tmp_path / "regimes.csv", mode="a", header=not (tmp_path / "regimes.csv").exists(), index=False
        )
    tab = report.main_table(pd.read_csv(tmp_path / "runs.csv"))
    assert set(tab.family) == {"physics", "nn", "residual", "gated", "pinn"}
    assert (tab.seeds == 2).all()
    assert (tmp_path / "test_line__gated.npz").exists()


def test_variant_spec():
    assert runner.variant_spec("pinn@0.1")[1].pinn_weight == 0.1
    assert runner.variant_spec("gated:noaux")[1].aux_weight == 0.0
    assert runner.variant_spec("gated:fixed")[1].gate_inputs == "fixed"
    assert runner.variant_spec("nn")[0] == "nn"


def test_jobs_for_suites():
    assert len(runner.jobs_for("main", ["a", "b"], [0, 1, 2])) == 2 * 4 * 3
    assert len(runner.jobs_for("gate", ["a"], [0])) == 4


def test_config_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seeds: [0, 1]\ntasks: [pendulum]\n")
    cfg = gp.config.BenchConfig.from_yaml(p)
    assert cfg.seeds == [0, 1] and cfg.task_names() == ["pendulum"]

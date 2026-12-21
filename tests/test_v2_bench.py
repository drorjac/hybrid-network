import functools
import json
import sys

import numpy as np
import pandas as pd
import pytest

import gatedphys as gp
from gatedphys.bench import report_v2, runner
from gatedphys.tasks import base


def test_variant_spec_new_variants():
    for opt in runner.SYMRES_OPTS:
        v = "symres" + (f":{opt}" if opt else "")
        fam, cfg = runner.variant_spec(v)
        assert fam == "symres"
    for opt in runner.MIXTURE_OPTS:
        v = "mixture" + (f":{opt}" if opt else "")
        assert runner.variant_spec(v)[0] == "mixture"
    assert runner.variant_spec("symres:libminus")[1].lib == "minus"
    assert runner.variant_spec("symres:minus")[1].lib == "minus"
    cfg = runner.variant_spec("mixture:stack")[1]
    assert not cfg.use_net and cfg.mix_gate == "global"
    assert runner.variant_spec("symres:joint-noortho")[1].ortho_weight == 0.0
    with pytest.raises(ValueError):
        runner.variant_spec("symres:nope")


def _pinn_dev(path, tasks):
    rows = [
        {"task": t, "variant": f"pinn@{w}", "split": "val", "frac": 1.0, "nrmse": n}
        for t in tasks
        for w, n in (("0.1", 0.3), ("1", 0.2))
    ]
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path / "runs.csv", index=False)
    return path


def test_jobs_for_v2_counts(tmp_path):
    allt = (*runner.SIMULATED, "cml_openmesh", "cml_openmrg", "nasa_battery", "solar_surfrad")
    assert len(runner.jobs_for("v2dev", allt, [0, 1, 2])) == 192  # cut rule 2b: seeds 0-1
    assert len(runner.jobs_for("v2base", allt, [0, 1, 2])) == 96
    assert len(runner.jobs_for("v2abl", allt, [0, 1, 2])) == 69  # cut rule 2c
    assert len(runner.jobs_for("v2curves", allt, [0, 1])) == 192  # cut rule 2a
    dev = _pinn_dev(tmp_path / "dev", runner.SIMULATED)
    jobs = runner.jobs_for(
        "v2confirm", runner.SIMULATED, [0], data_seeds=[1001, 1002, 1003, 1004, 1005], pinn_from=[dev]
    )
    assert (
        len(jobs) == 625
        and all(j.variant != "pinn@0.1" for j in jobs)
        and {j.data_seed for j in jobs} == {1001, 1002, 1003, 1004, 1005}
    )
    assert len(runner.jobs_for("v2pilot", allt, [0])) == 24


def test_confirm_requires_a_pinn_selection(tmp_path):
    """Review finding 6: no silent pinn@0.1 in the confirmatory run."""
    dev = _pinn_dev(tmp_path / "dev", ["pendulum"])
    with pytest.raises(ValueError, match="real_gas"):
        runner.jobs_for("v2confirm", ["pendulum", "real_gas"], [0], data_seeds=[1001], pinn_from=[dev])
    # the old suites keep their default
    assert runner.best_pinn_variant(tmp_path / "none", "real_gas") == "pinn@0.1"


def test_key_format():
    assert runner.Job("a", "nn", 1).key == "a|nn|1|1"
    assert runner.Job("a", "nn", 1, 0.5).key == "a|nn|1|0.5"
    assert runner.Job("a", "nn", 0, 1.0, 1001).key == "a|nn|0|1|d1001"


def test_csv_migration_keeps_rows(tmp_path):
    old = runner.RUN_COLS[:18]
    df = pd.DataFrame([dict.fromkeys(old, i) for i in range(5)])
    df.to_csv(tmp_path / "runs.csv", index=False)
    runner.migrate_runs(tmp_path / "runs.csv")
    new = pd.read_csv(tmp_path / "runs.csv")
    assert list(new.columns) == runner.RUN_COLS and len(new) == 5
    assert (new["task"] == np.arange(5)).all()


def test_failed_fit_is_recorded(tmp_path, line_task, monkeypatch):
    monkeypatch.setitem(base._REGISTRY, "test_line", type(line_task))
    runner._TASKS.clear()
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "fit", boom)
    runs, regimes = runner.run_job(runner.Job("test_line", "residual", 0), str(tmp_path))
    assert len(calls) == 2 and regimes == []
    assert {r["split"] for r in runs} == {"train", "val", "test", "ood"}
    assert all(r["failed"] == 1 and "boom" in r["error"] and r["model_seed"] == 100 for r in runs)


def test_failure_outside_fit_is_recorded(tmp_path, line_task, monkeypatch):
    """Review finding 5: errors after the fit (summaries, saving) and in task
    loading become failed rows after one retry, not errors.csv entries."""
    monkeypatch.setitem(base._REGISTRY, "test_line", type(line_task))
    runner._TASKS.clear()
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise OSError("disk full")

    monkeypatch.setattr(runner.np, "savez_compressed", boom)
    runs, _ = runner.run_job(runner.Job("test_line", "physics", 0), str(tmp_path))
    assert len(calls) == 2
    assert {r["split"] for r in runs} == {"train", "val", "test", "ood"}
    assert all(r["failed"] == 1 and "disk full" in r["error"] for r in runs)
    runs, _ = runner.run_job(runner.Job("no_such_task", "physics", 0), str(tmp_path))
    assert len(runs) == 4 and all(r["failed"] == 1 for r in runs)


def test_resume_reruns_partial_jobs(tmp_path, line_task, monkeypatch):
    """Review finding 8: a job with missing split rows is not complete and
    its partial rows are replaced."""
    monkeypatch.setitem(base._REGISTRY, "test_line", type(line_task))
    runner._TASKS.clear()
    jobs = [runner.Job("test_line", "physics", 0), runner.Job("test_line", "nn", 0)]
    rows = [{"key": jobs[0].key, "split": s, "nrmse": 0.1} for s in ("train", "val", "test", "ood")]
    rows += [{"key": jobs[1].key, "split": s, "nrmse": 0.2} for s in ("train", "val")]
    p = tmp_path / "runs.csv"
    pd.DataFrame(rows).reindex(columns=runner.RUN_COLS).to_csv(p, index=False)
    assert runner.complete_keys(p, jobs) == {jobs[0].key}
    runner.drop_incomplete(p, {jobs[1].key})
    left = pd.read_csv(p)
    assert set(left.key) == {jobs[0].key} and len(left) == 4


def test_v2_job_rows(tmp_path, line_task, monkeypatch):
    monkeypatch.setitem(base._REGISTRY, "test_line", type(line_task))
    monkeypatch.setattr(type(line_task), "true_terms", {"y": {"x^2": 1.0}}, raising=False)
    runner._TASKS.clear()
    monkeypatch.setattr(runner, "TrainConfig", functools.partial(gp.TrainConfig, max_epochs=5))
    runs, _ = runner.run_job(runner.Job("test_line", "symres", 0), str(tmp_path))
    row = pd.DataFrame(runs).reindex(columns=runner.RUN_COLS)
    assert (row.failed == 0).all() and row.max_rss_mb.iloc[0] > 0
    assert row.alpha.notna().all() and row.sym_f1.notna().all()
    assert "support" in json.loads(row.symbolic.iloc[0])
    z = np.load(tmp_path / "test_line__symres.npz")
    assert "test_support" in z


def _synthetic_runs(effect: float = 0.0, fail_cells: int = 0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    plan = report_v2.planned_confirm()
    for r in plan.itertuples():
        base_ = {"physics": 0.3, "nn": 0.2, "residual": 0.1, "gated": 0.1, "pinn": 0.2}.get(r.label, 0.1)
        if r.label in ("symres", "mixture"):
            base_ *= np.exp(effect)
        params = {}
        if r.task == "oscillator_inverse":
            params = {"zeta": 0.08 * (1 + rng.normal(0, 0.05)), "omega": 2.5 * (1 + rng.normal(0, 0.02))}
        if r.task == "pendulum_drag_inverse":
            params = {"gamma": 0.1 * (1 + rng.normal(0, 0.05))}
        for split in ("test", "ood"):
            rows.append(
                {
                    "task": r.task,
                    "variant": "pinn@0.1" if r.label == "pinn" else r.label,
                    "seed": 0,
                    "frac": 1.0,
                    "split": split,
                    "data_seed": r.data_seed,
                    "failed": 0,
                    "nrmse": base_ * np.exp(rng.normal(0, 0.05)),
                    "params": json.dumps(params),
                    "key": f"{r.task}|{r.label}|0|1|d{r.data_seed}",
                    "alpha_fallback": 0,
                    "sym_f1": 1.0,
                    "sym_coef_err": 0.1,
                    "support_mean": 0.9,
                }
            )
    df = pd.DataFrame(rows)
    if fail_cells:
        idx = df.index[(df.label if "label" in df else df.variant) == "symres"][: 2 * fail_cells]
        df.loc[idx, "failed"] = 1
        df.loc[idx, "nrmse"] = np.nan
    return df


def test_confirm_analysis_on_synthetic_runs(tmp_path):
    _synthetic_runs(effect=-0.2).to_csv(tmp_path / "runs.csv", index=False)
    res = report_v2.write_confirm(tmp_path, tmp_path / "confirm.md")
    prim = res["primary"].set_index("id")
    assert prim.loc["PR1", "ratio"] == pytest.approx(np.exp(-0.2), rel=0.03)
    assert prim.loc["PR1", "rejected"] and prim.loc["PR3", "rejected"]
    assert res["pr1s"]["tested"] and res["pr1s"]["rejected"]
    assert set(res["secondary"].id) == {"S1b-zeta", "S1b-omega", "S1b-gamma", "S3", "S4"}
    assert (tmp_path / "confirm.md").read_text().startswith("# V2 confirmatory results")
    _synthetic_runs(effect=0.3).to_csv(tmp_path / "runs.csv", index=False)
    res = report_v2.write_confirm(tmp_path, tmp_path / "confirm.md")
    assert not res["primary"].set_index("id").loc["PR1", "rejected"]


def test_failure_penalty_rule(tmp_path):
    df = _synthetic_runs(fail_cells=1)
    df["label"] = np.where(df.variant.str.startswith("pinn@"), "pinn", df.variant)
    pen = report_v2.penalised_nrmse(df, report_v2.planned_confirm())
    failed = pen[pen.failed]
    assert len(failed) == 2
    for r in failed.itertuples():
        cell = pen[
            (pen.task == r.task) & (pen.data_seed == r.data_seed) & (pen.split == r.split) & ~pen.failed
        ]
        phys = cell[cell.label == "physics"].nrmse.iloc[0]
        assert r.nrmse == pytest.approx(max(2 * phys, 1.5 * cell.nrmse.max()))
    # a missing planned fit counts as a failure; nothing is dropped
    pen2 = report_v2.penalised_nrmse(df[df.label != "mixture:stack"], report_v2.planned_confirm())
    assert pen2[pen2.label == "mixture:stack"].failed.all()
    assert len(pen2) == len(pen)


def test_missing_task_stays_in_the_plan(tmp_path):
    """Review finding 1: a task with no rows is in the plan, counted as
    failed, and the analysis stops because its penalty is undefined."""
    df = _synthetic_runs()
    df = df[df.task != "real_gas"]
    df.to_csv(tmp_path / "runs.csv", index=False)
    with pytest.raises(report_v2.IncompleteRun, match="real_gas"):
        report_v2.write_confirm(tmp_path, tmp_path / "c.md")
    d = report_v2.load_runs(tmp_path)
    pen = report_v2.penalised_nrmse(d, report_v2.planned_confirm())
    assert pen[pen.task == "real_gas"].failed.all()


def test_physics_failure_stops_the_analysis(tmp_path):
    df = _synthetic_runs()
    sel = (df.task == "pendulum") & (df.variant == "physics") & (df.data_seed == 1003)
    df.loc[sel, "failed"] = 1
    df.loc[sel, "nrmse"] = np.nan
    df.loc[(df.task == "pendulum") & (df.variant == "nn") & (df.data_seed == 1003), "failed"] = 1
    df.to_csv(tmp_path / "runs.csv", index=False)
    with pytest.raises(report_v2.IncompleteRun, match="pendulum/d1003"):
        report_v2.write_confirm(tmp_path, tmp_path / "c.md")


def test_param_penalty_uses_all_variants_of_the_cell():
    """Review finding 3: e_worst is taken over every planned variant."""
    df = _synthetic_runs()
    df["label"] = np.where(df.variant.str.startswith("pinn@"), "pinn", df.variant)
    cell = (df.task == "oscillator_inverse") & (df.data_seed == 1001) & (df.split == "test")
    df.loc[cell & (df.label == "physics"), "params"] = json.dumps({"zeta": 0.08 * 1.8, "omega": 2.5})
    df.loc[cell & (df.label == "symres"), "failed"] = 1
    e = report_v2.param_errors(df, "oscillator_inverse", "zeta", ["symres", "residual"])
    got = e[(e.data_seed == 1001) & (e.label == "symres")].err.iloc[0]
    assert got == pytest.approx(1.5 * 0.8)


def test_report_has_required_tables(tmp_path):
    """Review finding 7: S1 parameter errors with symres:nonet, fallback
    counts, per-dataset tables, S6 diagnostics and failure rates."""
    df = _synthetic_runs(effect=-0.2)
    df.loc[df.variant == "symres", "alpha_fallback"] = 1
    df["symbolic"] = json.dumps(
        {"support": ["v:x^3"], "n_units": 40, "cond": 10.0, "rank_T": 2, "projection_share": 0.01}
    )
    df["model_seed"] = 7
    df.to_csv(tmp_path / "runs.csv", index=False)
    res = report_v2.write_confirm(tmp_path, tmp_path / "c.md")
    text = (tmp_path / "c.md").read_text()
    pe = res["param_errors"]
    assert {"symres", "symres:nonet"} <= set(pe.variant) and "failures" in pe
    assert (res["fallbacks"].query("label == 'symres'").fallbacks == 5).all()
    assert "fail_a" in res["primary"] and "fail_a" in res["secondary"]
    assert {"design", "terms", "kappa"} <= set(res)
    assert len(res["per_dataset_runs"]) == len(report_v2.planned_confirm())
    for h in ("Alpha fallbacks per task", "Stage-A design", "### real_gas", "Relative physical-parameter"):
        assert h in text
    assert (tmp_path / "confirm_per_dataset.csv").exists()


def test_holm_and_tost_helpers():
    h = report_v2.holm({"a": 0.001, "b": 0.02, "c": 0.5})
    assert h["a"][0] and not h["b"][0] and not h["c"][0]
    assert h["a"][1] == pytest.approx(0.025 / 3)
    x = np.array([0.01, -0.02, 0.0, 0.015, -0.005])
    assert report_v2.one_sample_p(x, np.log(1.1), "less") < 0.01
    lo, hi = report_v2.clopper_pearson(0, 60)
    assert lo == 0 and 0.05 < hi < 0.07


@pytest.mark.skipif(sys.platform != "darwin", reason="recorded on macOS")
def test_golden_training_numbers():
    """Test NRMSE of existing families on pendulum, seed 0, two epochs,
    recorded before the V2 changes."""
    t = gp.tasks.get("pendulum")
    gold = {"residual": 0.009527254849672318, "gated": 0.024417640641331673, "pinn@0.1": 0.048539601266384125}
    for v, g in gold.items():
        fam, cfg = runner.variant_spec(v)
        r = gp.fit(gp.build_model(fam, t, cfg, seed=0), t, gp.TrainConfig(seed=0, max_epochs=2))
        assert r.metrics["test"]["nrmse"] == g


def test_checks_parse_seed_and_rebuild_the_fitted_kernel(tmp_path, line_task, monkeypatch):
    """Review finding 4: prediction files carry the data seed, and the kernel
    rebuilt for the diagnostics reproduces the kappa saved by the fit."""
    from gatedphys.bench import v2_checks

    assert v2_checks.parse_pred_name("pendulum__symres__d1001") == ("pendulum", "symres", 1001)
    assert v2_checks.parse_pred_name("pendulum__mixture:stack") == ("pendulum", "mixture:stack", 0)
    monkeypatch.setitem(base._REGISTRY, "test_line", type(line_task))
    runner._TASKS.clear()
    monkeypatch.setattr(runner, "TrainConfig", functools.partial(gp.TrainConfig, max_epochs=3))
    (tmp_path / "preds").mkdir()
    runs, _ = runner.run_job(runner.Job("test_line", "symres", 0), str(tmp_path / "preds"))
    pd.DataFrame(runs).reindex(columns=runner.RUN_COLS).to_csv(tmp_path / "runs.csv", index=False)
    z = np.load(tmp_path / "preds" / "test_line__symres.npz")
    task, kernel, mu, sd = v2_checks.rebuild_kernel("test_line", "symres", 0, int(runs[0]["model_seed"]))
    x = task.load().x[z["test_idx"]]
    np.testing.assert_allclose(kernel((x - mu) / sd)[:, 0], z["test_support"][:, 0], rtol=1e-5, atol=1e-6)
    res = v2_checks.diagnostics(tmp_path)
    kd = res["kappa_distance"]
    assert not kd.empty and set(kd.data_seed) == {0}


def test_confirm_mixture_uses_three_stacking_folds(monkeypatch):
    """Amendment A4 cut: confirmatory mixture jobs stack over 3 folds."""
    seen = {}

    def fake_build(family, task, cfg, seed=0):
        seen["cfg"] = cfg
        raise RuntimeError("stop")

    monkeypatch.setattr(runner, "build_model", fake_build)
    task = runner._task("pendulum", 1001)
    with pytest.raises(RuntimeError):
        runner._job_rows(runner.Job("pendulum", "mixture", 0, 1.0, 1001), task, 0, None)
    assert seen["cfg"].stack_folds == 3
    with pytest.raises(RuntimeError):
        runner._job_rows(runner.Job("pendulum", "mixture", 0), runner._task("pendulum"), 0, None)
    assert seen["cfg"].stack_folds == 5

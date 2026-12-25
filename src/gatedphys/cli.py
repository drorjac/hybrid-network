"""Command line: `gatedphys {tasks,download,fit,bench,report}`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cmd_tasks(args: argparse.Namespace) -> None:
    from . import tasks

    for n in tasks.names():
        t = tasks.get(n)
        flag = "" if t.available() else "  (data missing: gatedphys download)"
        print(f"{n:20s} {t.kind:9s} {t.summary}{flag}")


def _cmd_download(args: argparse.Namespace) -> None:
    from .datasets import SOURCES, download

    for name in args.names or list(SOURCES):
        print(f"{name}: {download(name)}")


def _cmd_fit(args: argparse.Namespace) -> None:
    from . import tasks
    from .bench.runner import variant_spec
    from .training import TrainConfig, build_model, fit

    task = tasks.get(args.task)
    family, mcfg = variant_spec(args.model)
    res = fit(
        build_model(family, task, mcfg, seed=args.seed),
        task,
        TrainConfig(seed=args.seed, train_fraction=args.frac, device=args.device),
    )
    out = {s: {k: round(v, 4) for k, v in m.items()} for s, m in res.metrics.items()}
    print(json.dumps({"metrics": out, "physical_parameters": res.physical_parameters}, indent=2))


def _cmd_bench(args: argparse.Namespace) -> None:
    from .bench.runner import jobs_for, run
    from .config import BenchConfig

    cfg = BenchConfig.from_yaml(args.config) if args.config else BenchConfig()
    if args.tasks:
        cfg.tasks = args.tasks
    if args.suites:
        cfg.suites = args.suites
    if args.seeds is not None:
        cfg.seeds = list(range(args.seeds))
        cfg.curve_seeds = cfg.seeds[: min(3, len(cfg.seeds))]
    if args.out:
        cfg.out = args.out
    if args.device:
        cfg.device = args.device
    out = Path(cfg.out)
    names = cfg.task_names()
    for suite in cfg.suites:
        seeds = cfg.curve_seeds if suite == "curves" else cfg.seeds
        print(f"suite {suite}: {len(names)} tasks")
        run(jobs_for(suite, names, seeds, out), out, cfg.workers or args.workers, device=cfg.device)


def _cmd_report(args: argparse.Namespace) -> None:
    from .bench.report import write_report

    write_report(Path(args.out), Path(args.figures), Path(args.doc))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="gatedphys", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tasks", help="list tasks").set_defaults(fn=_cmd_tasks)
    d = sub.add_parser("download", help="fetch real datasets")
    d.add_argument("names", nargs="*")
    d.set_defaults(fn=_cmd_download)
    f = sub.add_parser("fit", help="fit one model on one task")
    f.add_argument("task")
    f.add_argument("model", help="physics, nn, residual, gated, pinn@<w>, gated:<option>")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--frac", type=float, default=1.0)
    f.add_argument("--device", default="cpu", help="cpu (default), auto, gpu, cuda, cuda:N or mps")
    f.set_defaults(fn=_cmd_fit)
    b = sub.add_parser("bench", help="run benchmark suites")
    b.add_argument("--config")
    b.add_argument("--tasks", nargs="*")
    b.add_argument("--suites", nargs="*", choices=["main", "pinn", "gate", "curves"])
    b.add_argument("--seeds", type=int, help="use seeds 0..n-1")
    b.add_argument("--out")
    b.add_argument("--workers", type=int)
    b.add_argument("--device", help="cpu (default), auto, gpu, cuda, cuda:N or mps")
    b.set_defaults(fn=_cmd_bench)
    r = sub.add_parser("report", help="tables, figures and the results page")
    r.add_argument("--out", default="results/benchmark")
    r.add_argument("--figures", default="docs/figures")
    r.add_argument("--doc", default="docs/results.md")
    r.set_defaults(fn=_cmd_report)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()

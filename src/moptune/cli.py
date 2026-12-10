"""Command-line interface: moptune init | run | refine | import | analyze."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import optuna
import pandas as pd

from .analysis import analyse
from .config import SELECTION_METRICS, TEMPLATE, load_config
from .optimize import all_trials, import_results, n_cached, n_complete, refine, run, trials_frame


def _fmt_range(d: dict) -> str:
    return ", ".join(f"{k} in [{lo:.4g}, {hi:.4g}]" for k, (lo, hi) in d.items())


def _summary(rec: dict) -> str:
    b = rec["best"]
    lines = [f"Complete trials: {rec['n_complete_trials']}   Pareto-optimal: {rec['n_pareto']}"]
    w = rec.get("weights", {})
    if len(set(w.values())) > 1:
        lines.append("Weights (mean 1): " + ", ".join(f"{k} = {v:.3g}" for k, v in w.items()))
    m0 = rec.get("selection_metric", "augCheb")
    lines.append(f"Recommended configuration ({b['uid']}, selected by {m0}):")
    lines += [f"  {k} = {v:.6g}" for k, v in b["parameters"].items()]
    lines.append("Objectives   value   (shortfall from ideal | normalised: 0 = best on front, 1 = nadir)")
    for k, v in b["objectives"].items():
        lines.append(f"  {k} = {v:.6g}   ({b['shortfall_from_ideal'][k]:.4g} | {b['normalised_shortfall'][k]:.3f})")
    m = rec.get("selection_metric", "augCheb")
    others = [x for x in ("augCheb", "L2", "L1") if x != m]
    g = rec.get("selection_metric_gap_of_other_metric_winners", rec["augCheb_gap_of_other_metric_winners"])
    lines.append(f"Winners under {' / '.join(others)} are worse in {m} by "
                 + " / ".join(f"{g[x]:.3g}" for x in others) + " (normalised units)")
    if rec.get("best_is_front_corner") and m != "augCheb":
        best_for = [k for k, v in b["normalised_shortfall"].items() if v <= 1e-12]
        lines.append(f"Note: the {m} choice is an end point of the front (best achieved {', '.join(best_for)}). "
                     "Weighted sums often jump to such corners; compare with --metric augCheb.")
    no = rec["near_optimal"]
    lines.append(f"Near-optimal set (within {no['tolerance']:g} of best): {no['n']} configurations")
    lines.append(f"  {_fmt_range(no['parameter_range'])}")
    wp = rec["weight_perturbation"]
    around = "the given weights" if len(set(w.values())) > 1 else "equal"
    lines.append(f"Weights perturbed ~Dirichlet({wp['dirichlet_concentration']:g}) around {around}: "
                 f"{wp['n_distinct_winners']} distinct winners")
    lines.append(f"  90% of winners: {_fmt_range(wp['parameter_range_90pct'])}")
    return "\n".join(lines)


def _weights_arg(text: str):
    name, sep, value = text.partition("=")
    try:
        if not sep:
            raise ValueError
        return name.strip(), float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected OBJECTIVE=WEIGHT, got {text!r}") from None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="moptune", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="write a template config")
    p.add_argument("path", nargs="?", default="moptune.yaml")

    p = sub.add_parser("run", help="run or resume the search")
    p.add_argument("config")
    p.add_argument("--n-trials", type=int, help="total complete trials (overrides config)")
    p.add_argument("--n-jobs", type=int, help="parallel evaluations (overrides config)")
    p.add_argument("--progress", action="store_true", help="show a progress bar")

    p = sub.add_parser("refine", help="stage 2: focused search for the best compromise")
    p.add_argument("config")
    p.add_argument("--n-trials", type=int, default=200, help="refine trials (default 200)")
    p.add_argument("--n-jobs", type=int)
    p.add_argument("--sampler", choices=["cmaes", "tpe"], default="cmaes")
    p.add_argument("--progress", action="store_true")
    p.add_argument("--weight", type=_weights_arg, action="append", default=[], metavar="OBJECTIVE=W",
                   help="override an objective's weight (repeatable); each weighting gets its own refine study")
    p.add_argument("--metric", choices=SELECTION_METRICS,
                   help="selection metric to optimise (overrides search.selection_metric)")

    p = sub.add_parser("import", help="add already-evaluated configurations from a CSV")
    p.add_argument("config"); p.add_argument("csv")

    p = sub.add_parser("analyze", help="Pareto front, compromise selection, robustness, plots")
    p.add_argument("config")
    p.add_argument("--concentration", type=float, default=10.0,
                   help="Dirichlet concentration for the weight-stability check (default 10)")
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--tol", type=float, default=0.02,
                   help="near-optimal tolerance as a fraction of each trade-off range (default 0.02)")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--weight", type=_weights_arg, action="append", default=[], metavar="OBJECTIVE=W",
                   help="override an objective's weight (repeatable), e.g. --weight num_matches=2")
    p.add_argument("--metric", choices=SELECTION_METRICS,
                   help="selection metric for the recommendation (overrides search.selection_metric)")

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    # Optuna logs a traceback per caught failure at WARNING; moptune logs a one-line warning instead.
    optuna.logging.set_verbosity(optuna.logging.INFO if a.verbose else optuna.logging.ERROR)

    if a.cmd == "init":
        path = Path(a.path)
        if path.exists():
            print(f"{path} exists; not overwriting", file=sys.stderr)
            return 1
        path.write_text(TEMPLATE)
        print(f"wrote {path}")
        return 0

    cfg = load_config(a.config)
    if getattr(a, "weight", None):
        cfg.set_weights(dict(a.weight))
    if getattr(a, "metric", None):
        cfg.search.selection_metric = a.metric
    if a.cmd == "run":
        study = run(cfg, n_trials=a.n_trials, n_jobs=a.n_jobs, show_progress_bar=a.progress)
        df = trials_frame(cfg, study)
        n_fail = len([t for t in study.trials if t.state == optuna.trial.TrialState.FAIL])
        reused = f", {n_cached(study)} repeated configurations reused" if cfg.command.deterministic else ""
        print(f"{len(df)} complete trials ({n_fail} failed{reused}). Next: moptune analyze {a.config}")
        return 0
    if a.cmd == "refine":
        study = refine(cfg, n_trials=a.n_trials, n_jobs=a.n_jobs, sampler=a.sampler,
                       show_progress_bar=a.progress)
        reused = f" ({n_cached(study)} repeated configurations reused)" if cfg.command.deterministic else ""
        print(f"{n_complete(study)} complete refine trials{reused}. Next: moptune analyze {a.config}")
        return 0
    if a.cmd == "import":
        n = import_results(cfg, pd.read_csv(a.csv))
        print(f"imported {n} trials")
        return 0
    if a.cmd == "analyze":
        df = all_trials(cfg)
        res = analyse(cfg, df, concentration=a.concentration, n_draws=a.draws, tol=a.tol,
                      seed=cfg.search.seed)
        outdir = cfg.output_dir / "analysis"
        res.save(outdir)
        if not a.no_plots:
            from .plotting import all_plots
            all_plots(cfg, res, outdir)
        print(_summary(res.recommendation))
        print(f"\nResults written to {outdir}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

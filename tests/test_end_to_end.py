import numpy as np
import pandas as pd
import pytest

from moptune import all_trials, analyse, import_results, load_study, refine, run
from moptune.optimize import n_complete
from conftest import make_cfg


def test_run_resume_refine_analyse(tmp_path):
    cfg = make_cfg(tmp_path, n_trials=120, pop=20)
    # n_jobs=1 makes the run reproducible for the fixed seed: with parallel jobs the trial order
    # varies between runs, and |c - 0.5| < 0.1 failed in ~2 of 15 runs (parallelism is tested
    # in test_trial_budget.py)
    cfg.search.n_jobs = 1
    study = run(cfg)
    assert n_complete(study) >= 120
    study = run(cfg, n_trials=160)                     # resume towards a larger budget
    assert n_complete(study) >= 160

    refine(cfg, n_trials=60)
    df = all_trials(cfg)
    assert set(df["stage"]) == {"front", "refine"}

    res = analyse(cfg, df, n_draws=500)
    best = res.recommendation["best"]
    # DTLZ2: distance variable c must converge to 0.5; balanced point has similar normalised shortfalls
    assert abs(best["parameters"]["c"] - 0.5) < 0.1
    n = np.array(list(best["normalised_shortfall"].values()))
    assert n.max() - n.min() < 0.2
    res.save(tmp_path / "analysis")
    from moptune.plotting import all_plots
    all_plots(cfg, res, tmp_path / "analysis")
    assert (tmp_path / "analysis" / "pareto_parallel.png").exists()


def test_compromise_strategy_with_import(tmp_path):
    cfg = make_cfg(tmp_path, strategy="compromise", sampler="tpe", n_trials=80)
    # import a coarse grid evaluated "elsewhere"
    g = np.linspace(0, 1, 4)
    A, B, C = np.meshgrid(g, g, g)
    h = np.pi / 2
    grid = pd.DataFrame({"a": A.ravel(), "b": B.ravel(), "c": C.ravel()})
    gg = 1 + (grid.c - 0.5) ** 2
    grid["f1"] = gg * np.cos(grid.a * h) * np.cos(grid.b * h)
    grid["quality"] = 1 - gg * np.cos(grid.a * h) * np.sin(grid.b * h)
    grid["f3"] = gg * np.sin(grid.a * h)
    assert import_results(cfg, grid) == 64
    run(cfg)
    df = all_trials(cfg)
    assert (df["stage"] == "import").sum() == 64
    best = load_study(cfg, create=False).best_value
    assert best < 0.8          # fixed-scale Chebyshev; balanced front point scores ~0.577


def test_mismatched_existing_study_is_rejected(tmp_path):
    cfg = make_cfg(tmp_path, n_trials=2)
    run(cfg)
    cfg2 = make_cfg(tmp_path, strategy="compromise", sampler="tpe", n_trials=2)
    with pytest.raises(RuntimeError, match="different setup"):
        run(cfg2)

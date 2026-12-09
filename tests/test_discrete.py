"""Mixed search spaces: integer, stepped-float (discrete) and continuous parameters."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moptune import all_trials, analyse, import_results, refine, run
from moptune.config import ConfigError, Parameter, _from_dict
from moptune.optimize import n_complete

TOOL = Path(__file__).resolve().parent / "mixed_tool.py"


def mixed_cfg(tmp_path, strategy="front", sampler="nsga2", n_trials=120, pop=20, params=None):
    d = {
        "study_name": "mixed",
        "output_dir": str(tmp_path / "out"),
        "parameters": params or {"k": {"type": "int", "low": 0, "high": 20},
                                 "b": {"low": 0.0, "high": 1.0, "step": 0.05},
                                 "c": {"low": 0.0, "high": 1.0}},
        "objectives": {"f1": {"direction": "minimize", "ideal": 0, "scale": 1},
                       "quality": {"direction": "maximize", "ideal": 1, "scale": 1},
                       "f3": {"direction": "minimize", "ideal": 0, "scale": 1}},
        "command": {"args": [sys.executable, str(TOOL), "--k", "{k}", "--b", "{b}", "--c", "{c}"],
                    "timeout": 30},
        "search": {"strategy": strategy, "sampler": sampler, "n_trials": n_trials, "n_jobs": 2,
                   "population_size": pop, "n_startup_trials": 10, "seed": 0},
    }
    return _from_dict(d, base_dir=tmp_path)


def _on_grid(df):
    k_ok = (df["k"] == df["k"].round()).all() and df["k"].between(0, 20).all()
    b_ok = np.allclose(df["b"] * 20, (df["b"] * 20).round(), atol=1e-12)
    return k_ok and b_ok


# ---------------------------------------------------------------- config

@pytest.mark.parametrize("spec, msg", [
    ({"type": "int", "low": 0.5, "high": 3}, "integer"),
    ({"type": "int", "low": 0, "high": 10, "step": 1.5}, "integer"),
    ({"low": 0, "high": 1, "step": 0.3}, "multiple of step"),
    ({"low": 0, "high": 1, "step": 0}, "step must be > 0"),
    ({"low": 0.1, "high": 1, "step": 0.1, "log": True}, "log and step"),
    ({"type": "str", "low": 0, "high": 1}, "type must be"),
])
def test_invalid_discrete_parameters(tmp_path, spec, msg):
    with pytest.raises(ConfigError, match=msg):
        mixed_cfg(tmp_path, params={"x": spec, "c": {"low": 0, "high": 1}})


def test_clean_values():
    b = Parameter("b", 0.0, 1.0, step=0.05)
    assert b.clean(0.30000000000000004) == 0.3 and b.clean(0.15000000000000002) == 0.15
    assert b.contains(0.35) and not b.contains(0.33) and not b.contains(1.05)
    k = Parameter("k", 1, 64, type="int", log=True)
    k.validate()
    assert k.clean(4.0) == 4 and isinstance(k.clean(4.0), int)
    assert not k.contains(2.5) and k.contains(2)


# ---------------------------------------------------------------- end to end

def test_mixed_space_run_refine_analyse(tmp_path):
    cfg = mixed_cfg(tmp_path, n_trials=200, pop=20)
    # n_jobs=1: reproducible for the fixed seed. With parallel jobs the trial order varies, and on
    # this small budget ~1 in 20 runs ended in a neighbouring grid cell >10 % worse than the optimum
    cfg.search.n_jobs = 1
    assert n_complete(run(cfg)) >= 200             # the tool exits non-zero on unclean values
    rs = refine(cfg, n_trials=60)                   # WS-CMA-ES with margin on the discrete dims
    df = all_trials(cfg)
    assert set(df["stage"]) == {"front", "refine"}
    assert _on_grid(df)
    assert pd.api.types.is_integer_dtype(df["k"])

    res = analyse(cfg, df, n_draws=500)
    best = res.recommendation["best"]["parameters"]
    assert isinstance(best["k"], int)

    # Compare with the exact optimum: brute force over the 21 x 21 grid at c = 0.5, scored with
    # the same frozen normalisation that refine used. (c itself is only weakly identified on a
    # coarse grid: c = 0.6 inflates every objective by 1 %, so it is checked loosely.)
    lo, rng = np.array(rs.user_attrs["lo"]), np.array(rs.user_attrs["rng"])

    def score(k, b, c):
        a, g, h = k / 20, (c - 0.5) ** 2, np.pi / 2
        d = (1 + g) * np.array([np.cos(a * h) * np.cos(b * h), np.cos(a * h) * np.sin(b * h), np.sin(a * h)])
        z = (d - lo) / rng
        return z.max() + 1e-3 * z.sum()

    exact = min(score(k, j / 20, 0.5) for k in range(21) for j in range(21))
    assert score(best["k"], best["b"], best["c"]) < 1.10 * exact
    assert abs(best["c"] - 0.5) < 0.25
    json.dumps(res.recommendation)                  # ints serialise cleanly
    from moptune.plotting import all_plots
    all_plots(cfg, res, tmp_path / "analysis")
    assert (tmp_path / "analysis" / "parameters_vs_score.png").exists()


@pytest.mark.parametrize("strategy, sampler", [
    ("front", "nsga3"), ("front", "tpe"), ("front", "random"), ("front", "qmc"),
    ("compromise", "cmaes"), ("compromise", "tpe"),
])
def test_every_sampler_handles_mixed_space(tmp_path, strategy, sampler):
    if sampler == "qmc":
        pytest.importorskip("scipy")      # optuna's QMCSampler needs scipy
    cfg = mixed_cfg(tmp_path, strategy=strategy, sampler=sampler, n_trials=30)
    study = run(cfg)
    assert n_complete(study) >= 30                  # no failed trials: all values were clean
    assert _on_grid(all_trials(cfg))


def test_import_skips_off_grid_rows(tmp_path):
    cfg = mixed_cfg(tmp_path, strategy="compromise", sampler="tpe", n_trials=5)
    grid = pd.DataFrame({"k": [0, 10, 20, 2.5, 4.0], "b": [0.0, 0.5, 1.0, 0.5, 0.33], "c": [0.5] * 5,
                         "f1": [1.0] * 5, "quality": [0.0] * 5, "f3": [0.0] * 5})
    assert import_results(cfg, grid) == 3           # k = 2.5 and b = 0.33 are off-grid
    df = all_trials(cfg)
    assert sorted(df["k"]) == [0, 10, 20]


def test_changing_float_to_int_on_existing_study_is_rejected(tmp_path):
    p = {"k": {"low": 0, "high": 20}, "b": {"low": 0, "high": 1}, "c": {"low": 0, "high": 1}}
    cfg = mixed_cfg(tmp_path, n_trials=1, params=p)
    from moptune import load_study
    load_study(cfg)
    with pytest.raises(RuntimeError, match="different setup"):
        load_study(mixed_cfg(tmp_path, n_trials=1))

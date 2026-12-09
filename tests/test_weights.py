"""Objective weights: selection, robustness check, refine and the compromise strategy."""
import sys

import numpy as np
import pandas as pd
import pytest

from moptune import all_trials, analyse, refine, run
from moptune.cli import main
from moptune.config import ConfigError, _from_dict
from moptune.optimize import n_complete, refine_study_name
from conftest import make_cfg


def two_obj_cfg(tmp_path, w_match=1.0, w_ma=1.0):
    d = {"study_name": "w", "output_dir": str(tmp_path / "out"),
         "parameters": {"t": {"low": 0, "high": 1}},
         "objectives": {"num_matches": {"direction": "maximize", "ideal": 94.0, "weight": w_match},
                        "num_multiple_assignments": {"direction": "minimize", "ideal": 0.0, "weight": w_ma}},
         "command": {"args": ["true"]}}
    return _from_dict(d, base_dir=tmp_path)


def linear_front(n=1401):
    # front from (80 matches, 0 MA) to (94 matches, 30 MA), plus dominated points
    t = np.linspace(0, 1, n)
    front = pd.DataFrame({"t": t, "num_matches": 80 + 14 * t, "num_multiple_assignments": 30 * t})
    dominated = front.assign(num_matches=front.num_matches - 3, num_multiple_assignments=front.num_multiple_assignments + 5)
    return pd.concat([front, dominated], ignore_index=True)


@pytest.mark.parametrize("w, matches, ma", [(1, 87.0, 15.0), (2, 94 - 14 / 3, 20.0), (4, 94 - 14 / 5, 24.0)])
def test_weight_moves_the_compromise_as_derived(tmp_path, w, matches, ma):
    # weighted Chebyshev on a straight front: w * n_matches = n_ma and n_matches + n_ma = 1
    # -> n_matches = 1 / (1 + w): 1/2, 1/3, 1/5 of the matches trade-off range
    res = analyse(two_obj_cfg(tmp_path, w_match=w), linear_front(), n_draws=200)
    best = res.recommendation["best"]["objectives"]
    assert best["num_matches"] == pytest.approx(matches, abs=0.02)
    assert best["num_multiple_assignments"] == pytest.approx(ma, abs=0.05)
    assert res.recommendation["weights"]["num_matches"] == pytest.approx(2 * w / (1 + w))   # mean-1 scaling


def test_only_ratio_matters(tmp_path):
    a = analyse(two_obj_cfg(tmp_path, 2, 1), linear_front(), n_draws=200).recommendation
    b = analyse(two_obj_cfg(tmp_path, 6, 3), linear_front(), n_draws=200).recommendation
    assert a["best"]["uid"] == b["best"]["uid"] and a["weights"] == b["weights"]


def test_weight_perturbation_is_centred_on_the_weights(tmp_path):
    # winners under perturbed weights spread around the weighted compromise, not the equal one
    rec = analyse(two_obj_cfg(tmp_path, 4, 1), linear_front(), n_draws=2000).recommendation
    lo, hi = rec["weight_perturbation"]["objective_range_90pct"]["num_matches"]
    assert lo < 94 - 14 / 5 < hi and lo > 87.0


@pytest.mark.parametrize("w", [0, -1, float("inf")])
def test_invalid_weight(tmp_path, w):
    with pytest.raises(ConfigError, match="weight must be > 0"):
        two_obj_cfg(tmp_path, w_match=w)


def test_each_weighting_has_its_own_refine_study(tmp_path):
    cfg = make_cfg(tmp_path, n_trials=60, pop=20)
    run(cfg)
    r_eq = refine(cfg, n_trials=8)
    assert r_eq.study_name == "t__refine"                      # unchanged name for equal weights
    cfg.set_weights({"quality": 3})
    assert refine_study_name(cfg) == "t__refine_w1-3-1"
    r_w = refine(cfg, n_trials=8)
    assert n_complete(r_eq) == n_complete(r_w) == 8
    assert len(list((cfg.output_dir / "trials_refine").iterdir())) == 8
    assert len(list((cfg.output_dir / "trials_refine_w1-3-1").iterdir())) == 8
    df = all_trials(cfg)                                       # evaluations of both refine studies
    assert (df["stage"] == "refine").sum() == 16 and df["uid"].is_unique
    assert df["uid"].str.startswith("refine_w1-3-1-").sum() == 8
    # weighted refine is steered towards high quality: its mean quality beats the equal-weight one
    q = df[df.stage == "refine"].groupby(df["uid"].str.startswith("refine_w"))["quality"].mean()
    assert q[True] > q[False]


def test_compromise_strategy_rejects_changed_weights(tmp_path):
    cfg = make_cfg(tmp_path, strategy="compromise", sampler="tpe", n_trials=3)
    cfg.set_weights({"f1": 2})
    run(cfg)
    cfg2 = make_cfg(tmp_path, strategy="compromise", sampler="tpe", n_trials=3)   # equal weights
    with pytest.raises(RuntimeError, match="different setup"):
        run(cfg2)


def test_cli_weight_override(tmp_path, capsys):
    import yaml
    cfg = make_cfg(tmp_path, n_trials=40, pop=20)
    run(cfg)
    d = {"study_name": "t", "output_dir": str(cfg.output_dir),
         "parameters": {p.name: {"low": p.low, "high": p.high} for p in cfg.parameters},
         "objectives": {o.name: {"direction": o.direction, "ideal": o.ideal} for o in cfg.objectives},
         "command": {"args": cfg.command.args}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    assert main(["analyze", str(path), "--no-plots", "--draws", "200", "--weight", "quality=2"]) == 0
    out = capsys.readouterr().out
    assert "Weights (mean 1): f1 = 0.75, quality = 1.5, f3 = 0.75" in out
    assert "around the given weights" in out
    with pytest.raises(ConfigError, match="unknown objective"):
        main(["analyze", str(path), "--no-plots", "--weight", "nope=2"])

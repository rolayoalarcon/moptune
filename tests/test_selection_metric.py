"""search.selection_metric: augCheb (default), L1 or L2 drives analyze, refine and 'compromise'."""
import numpy as np
import pandas as pd
import pytest
import yaml

from moptune import all_trials, analyse, load_study, refine, run
from moptune.analysis import normalise, pareto_mask, scores, shortfalls, weight_stability
from moptune.cli import main
from moptune.config import ConfigError
from moptune.optimize import refine_study_name
from conftest import make_cfg
from test_weights import linear_front, two_obj_cfg


def quarter_circle(n=201):
    # concave front for minimisation (shortfalls on a quarter circle), plus dominated points
    t = np.linspace(0, np.pi / 2, n)
    f = pd.DataFrame({"t": t, "num_matches": 94 - 10 * np.cos(t), "num_multiple_assignments": 10 * np.sin(t)})
    dom = f.assign(num_multiple_assignments=f.num_multiple_assignments + 3)
    return pd.concat([f, dom], ignore_index=True)


def cfg_with(tmp_path, metric, **w):
    cfg = two_obj_cfg(tmp_path, **w)
    cfg.search.selection_metric = metric
    cfg.validate()
    return cfg


def test_invalid_metric(tmp_path):
    cfg = two_obj_cfg(tmp_path)
    cfg.search.selection_metric = "L3"
    with pytest.raises(ConfigError, match="selection_metric"):
        cfg.validate()


def test_concave_front_L1_picks_a_corner_augcheb_the_middle(tmp_path):
    df = quarter_circle()
    aug = analyse(cfg_with(tmp_path, "augCheb"), df, n_draws=300).recommendation
    l1 = analyse(cfg_with(tmp_path, "L1"), df, n_draws=300).recommendation
    n_aug = np.array(list(aug["best"]["normalised_shortfall"].values()))
    n_l1 = np.array(list(l1["best"]["normalised_shortfall"].values()))
    assert abs(n_aug[0] - n_aug[1]) < 0.02 and not aug["best_is_front_corner"]
    assert n_l1.min() <= 1e-12 and l1["best_is_front_corner"]
    assert l1["selection_metric"] == "L1" and aug["selection_metric"] == "augCheb"
    assert l1["best"]["uid"] == l1["winner_by_metric"]["L1"]
    assert aug["best"] == aug["per_metric"]["augCheb"]


def test_L1_on_a_straight_front_follows_the_weights(tmp_path):
    # on a straight front L1 is indifferent between all points at equal weights;
    # any weight > 1 on matches tips it to the all-matches corner (exchange-rate semantics)
    rec = analyse(cfg_with(tmp_path, "L1", w_match=1.2), linear_front(), n_draws=300).recommendation
    assert rec["best"]["objectives"]["num_matches"] == pytest.approx(94)
    rec = analyse(cfg_with(tmp_path, "L1", w_ma=1.2), linear_front(), n_draws=300).recommendation
    assert rec["best"]["objectives"]["num_matches"] == pytest.approx(80)


def test_selection_metric_drives_near_optimal_and_convergence(tmp_path):
    df = quarter_circle()
    res = analyse(cfg_with(tmp_path, "L2"), df, n_draws=300, tol=0.01)
    best = res.front["L2"].min()
    assert (res.near_optimal["L2"] <= best + 0.01).all()
    assert len(res.near_optimal) == (res.front["L2"] <= best + 0.01).sum()
    assert "best_L2" in res.convergence.columns
    assert res.convergence["best_L2"].iloc[-1] == pytest.approx(best)


@pytest.mark.parametrize("metric", ["augCheb", "L1", "L2"])
def test_weight_stability_uses_the_metric(metric):
    t = np.linspace(0, np.pi / 2, 101)
    N = np.column_stack([1 - np.cos(t), 1 - np.sin(t)])     # convex front: every metric has an interior optimum
    p = weight_stability(N, n_draws=4000, seed=0, metric=metric, concentration=1e6)  # ~no perturbation
    assert p.argmax() == scores(N)[metric].argmin()


def test_refine_with_L1(tmp_path):
    cfg = make_cfg(tmp_path, n_trials=60, pop=20)
    run(cfg)
    cfg.search.selection_metric = "L1"
    assert refine_study_name(cfg) == "t__refine_L1"
    rs = refine(cfg, n_trials=10)
    assert rs.user_attrs["selection_metric"] == "L1"
    lo, rng = np.array(rs.user_attrs["lo"]), np.array(rs.user_attrs["rng"])
    for t in rs.trials:                                   # trial value = L1 of the frozen-normalised shortfalls
        obj = t.user_attrs["objectives"]
        d = np.array([o.shortfall(obj[o.name]) for o in cfg.objectives])
        assert t.value == pytest.approx(((d - lo) / rng).sum())
    cfg.set_weights({"f1": 2})
    assert refine_study_name(cfg) == "t__refine_w2-1-1_L1"
    df = all_trials(cfg)
    assert df["uid"].str.startswith("refine_L1-").sum() == 10


def test_compromise_strategy_with_L1_and_metric_change_rejected(tmp_path):
    cfg = make_cfg(tmp_path, strategy="compromise", sampler="tpe", n_trials=5)
    cfg.search.selection_metric = "L1"
    study = run(cfg)
    for t in study.trials:
        obj = t.user_attrs["objectives"]
        assert t.value == pytest.approx(sum(o.shortfall(obj[o.name]) / o.scale for o in cfg.objectives))
    cfg2 = make_cfg(tmp_path, strategy="compromise", sampler="tpe", n_trials=5)   # back to augCheb
    with pytest.raises(RuntimeError, match="different setup"):
        run(cfg2)


def test_cli_metric_override(tmp_path, capsys):
    cfg = make_cfg(tmp_path, n_trials=60, pop=20)
    run(cfg)
    d = {"study_name": "t", "output_dir": str(cfg.output_dir),
         "parameters": {p.name: {"low": p.low, "high": p.high} for p in cfg.parameters},
         "objectives": {o.name: {"direction": o.direction, "ideal": o.ideal} for o in cfg.objectives},
         "command": {"args": cfg.command.args}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    assert main(["analyze", str(path), "--draws", "200", "--metric", "L1"]) == 0
    out = capsys.readouterr().out
    assert "selected by L1" in out and "Winners under augCheb / L2 are worse in L1 by" in out
    rec = __import__("json").loads((cfg.output_dir / "analysis" / "recommendation.json").read_text())
    assert rec["selection_metric"] == "L1"
    assert "best_L1" in pd.read_csv(cfg.output_dir / "analysis" / "convergence.csv").columns
    assert (cfg.output_dir / "analysis" / "convergence.png").exists()
    with pytest.raises(SystemExit):
        main(["analyze", str(path), "--metric", "L3"])

"""The two-objective / three-hyperparameter example in examples/arraylib_sim.yaml runs end to end."""
import sys

from moptune import all_trials, analyse, load_config, refine, run
from moptune.optimize import n_cached, n_complete
from conftest import EXAMPLES


def test_arraylib_example(tmp_path):
    cfg = load_config(EXAMPLES / "arraylib_sim.yaml")
    cfg.output_dir = tmp_path / "out"
    cfg.command.args[0] = sys.executable          # the interpreter running the tests has numpy
    cfg.search.n_jobs = 2
    study = run(cfg, n_trials=160)
    assert n_complete(study) == 160 and n_cached(study) > 0   # deterministic: repeats reused
    refine(cfg, n_trials=30)

    df = all_trials(cfg)
    assert len(df) == 190 and not df.duplicated(cfg.param_names).any()
    res = analyse(cfg, df, n_draws=300)
    f = res.front
    # the front spans the trade-off: (nearly) all matches with many multiple assignments,
    # down to no multiple assignments with far fewer matches (exact front: 94/98 ... 43/0)
    assert f["num_matches"].max() >= 92
    assert f["num_multiple_assignments"].min() <= 3
    assert f["num_multiple_assignments"].max() > 40
    best = res.recommendation["best"]
    assert isinstance(best["parameters"]["global_thr"], int) and isinstance(best["parameters"]["max_wells"], int)
    assert 0.0 <= best["parameters"]["local_thr"] <= 1.0

    # weighting matches more moves the recommendation towards more matches
    cfg.set_weights({"num_matches": 3})
    heavier = analyse(cfg, df, n_draws=300).recommendation["best"]["objectives"]["num_matches"]
    assert heavier > best["objectives"]["num_matches"]

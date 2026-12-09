"""moptune launches no more tool runs than needed to reach n_trials COMPLETE trials."""
import sys

import pytest

from moptune import refine, run
from moptune.optimize import n_complete
from conftest import EXAMPLES, make_cfg


def tool_runs(cfg, sub="trials"):
    return len(list((cfg.output_dir / sub).iterdir()))


@pytest.mark.parametrize("n_trials, n_jobs", [(5, 10), (13, 4), (1, 1)])
def test_no_overshoot_with_parallel_jobs(tmp_path, n_trials, n_jobs):
    cfg = make_cfg(tmp_path, n_trials=n_trials)
    cfg.search.n_jobs = n_jobs
    study = run(cfg)
    assert n_complete(study) == n_trials
    assert len(study.trials) == n_trials == tool_runs(cfg)


def test_failed_trials_are_topped_up_exactly(tmp_path):
    args = [sys.executable, str(EXAMPLES / "dtlz2_tool.py"), "--a", "{a}", "--b", "{b}", "--c", "{c}",
            "--fail-prob", "0.3"]
    cfg = make_cfg(tmp_path, args=args, n_trials=40)
    cfg.search.n_jobs = 4
    study = run(cfg)
    n_fail = sum(t.state.name == "FAIL" for t in study.trials)
    assert n_complete(study) == 40
    assert n_fail > 0 and tool_runs(cfg) == 40 + n_fail     # every extra run is a failure retry
    study = run(cfg, n_trials=50)                            # resume: tops up to the new total
    assert n_complete(study) == 50


def test_refine_budget_is_exact(tmp_path):
    cfg = make_cfg(tmp_path, n_trials=40)
    cfg.search.n_jobs = 4
    run(cfg)
    rs = refine(cfg, n_trials=7, n_jobs=10)
    assert n_complete(rs) == len(rs.trials) == 7 == tool_runs(cfg, "trials_refine")


def test_always_failing_command_stops(tmp_path):
    cfg = make_cfg(tmp_path, args=[sys.executable, "-c", "import sys; sys.exit(1)"], n_trials=5)
    with pytest.raises(RuntimeError, match="in a row failed"):
        run(cfg)
    assert tool_runs(cfg) == 20                              # max(20, 2 * n_jobs) attempts, then stop

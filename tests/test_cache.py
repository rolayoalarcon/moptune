"""command.deterministic: repeated configurations reuse the stored result."""
import sys
import threading
import time
from pathlib import Path

import pytest

from moptune import all_trials, load_study, refine, run
from moptune.optimize import CACHED_ATTR, OBJ_ATTR, ResultCache, n_cached, n_complete, trials_frame
from test_discrete import TOOL, mixed_cfg


def tool_runs(cfg, sub="trials"):
    d = cfg.output_dir / sub
    return len(list(d.iterdir())) if d.exists() else 0


def det_cfg(tmp_path, **kw):
    cfg = mixed_cfg(tmp_path, **kw)
    cfg.command.deterministic = True
    return cfg


def test_repeats_are_reused_and_not_counted(tmp_path):
    cfg = det_cfg(tmp_path, n_trials=200, pop=20)
    study = run(cfg)
    assert n_complete(study) == 200 == tool_runs(cfg)        # budget = configurations actually evaluated
    hits = [t for t in study.trials if CACHED_ATTR in t.user_attrs]
    assert len(hits) == n_cached(study) > 0                  # NSGA-II does re-propose configurations
    by_uid = {f"front-{t.number}": t for t in study.trials}
    for t in hits:
        src = by_uid[t.user_attrs[CACHED_ATTR]]
        assert t.params == src.params and t.user_attrs[OBJ_ATTR] == src.user_attrs[OBJ_ATTR]
        assert t.values == src.values
    df = trials_frame(cfg, study)                            # analysis table: evaluated trials only
    assert len(df) == 200 and not df.duplicated(["k", "b", "c"]).any()


def test_refine_reuses_stage1_results(tmp_path):
    cfg = det_cfg(tmp_path, n_trials=60, pop=20)
    study = run(cfg)
    # refine with TPE enqueues the best stage-1 compromise first: that must be a cache hit
    rs = refine(cfg, n_trials=10, sampler="tpe")
    first = rs.trials[0]
    assert CACHED_ATTR in first.user_attrs and first.user_attrs[CACHED_ATTR].startswith("front-")
    assert n_complete(rs) == 10 == tool_runs(cfg, "trials_refine")
    df = all_trials(cfg)
    assert not df.duplicated(["k", "b", "c"]).any()


def test_exhausted_discrete_space_stops(tmp_path, caplog):
    params = {"k": {"type": "int", "low": 0, "high": 2}, "b": {"low": 0, "high": 1, "step": 0.5},
              "c": {"type": "int", "low": 0, "high": 1}}          # 3 x 3 x 2 = 18 configurations
    cfg = det_cfg(tmp_path, sampler="random", n_trials=50, params=params)
    study = run(cfg)                                          # must terminate, not loop forever
    assert n_complete(study) == 18 == tool_runs(cfg)
    assert "exhausted" in caplog.text


def test_parallel_duplicates_run_the_tool_once(tmp_path):
    cfg = det_cfg(tmp_path)
    cache = ResultCache(cfg)
    calls = []

    def slow_eval():
        calls.append(1)
        time.sleep(0.2)
        return {"f1": 1.0, "quality": 0.5, "f3": 0.0}

    params = {"k": 3, "b": 0.25, "c": 0.123}
    out = []
    threads = [threading.Thread(target=lambda i=i: out.append(cache.get_or_evaluate(params, f"front-{i}", slow_eval)))
               for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert sorted(src is None for _, src in out) == [False] * 4 + [True]


def test_off_by_default(tmp_path):
    cfg = mixed_cfg(tmp_path, n_trials=100, pop=20)
    study = run(cfg)
    assert n_cached(study) == 0 and tool_runs(cfg) == 100

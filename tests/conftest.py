import sys
from pathlib import Path

import pytest

from moptune.config import _from_dict

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make_cfg(tmp_path, args=None, strategy="front", sampler="nsga2", n_trials=100, pop=20, **cmd):
    d = {
        "study_name": "t",
        "output_dir": str(tmp_path / "out"),
        "parameters": {"a": {"low": 0, "high": 1}, "b": {"low": 0, "high": 1}, "c": {"low": 0, "high": 1}},
        "objectives": {"f1": {"direction": "minimize", "ideal": 0, "scale": 1},
                       "quality": {"direction": "maximize", "ideal": 1, "scale": 1},
                       "f3": {"direction": "minimize", "ideal": 0, "scale": 1}},
        "command": {"args": args or [sys.executable, str(EXAMPLES / "dtlz2_tool.py"),
                                     "--a", "{a}", "--b", "{b}", "--c", "{c}"], "timeout": 30, **cmd},
        "search": {"strategy": strategy, "sampler": sampler, "n_trials": n_trials, "n_jobs": 2,
                   "population_size": pop, "seed": 0},
    }
    return _from_dict(d, base_dir=tmp_path)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)

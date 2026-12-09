import sys
import textwrap

import pytest

from moptune.config import ConfigError
from moptune.evaluator import EvaluationError, evaluate
from conftest import make_cfg


def tool(tmp_path, body):
    p = tmp_path / "tool.py"
    p.write_text(textwrap.dedent(body))
    return [sys.executable, str(p)]


P = {"a": 0.1, "b": 0.2, "c": 0.3}


def test_parses_last_json_line_after_logs(tmp_path):
    cfg = make_cfg(tmp_path, tool(tmp_path, """
        import json
        print("loading...")
        print('{"not": "this"}')
        print(json.dumps({"f1": 1, "quality": 0.5, "f3": 2}))
    """))
    assert evaluate(cfg, P, tmp_path / "t0") == {"f1": 1.0, "quality": 0.5, "f3": 2.0}
    assert (tmp_path / "t0" / "stdout.txt").exists()


def test_placeholders_are_substituted_with_full_precision(tmp_path):
    cfg = make_cfg(tmp_path, tool(tmp_path, """
        import json, sys
        a = float(sys.argv[1])
        print(json.dumps({"f1": a, "quality": 0, "f3": 0}))
    """) + ["{a}"])
    x = 0.1234567890123456
    assert evaluate(cfg, {**P, "a": x}, tmp_path / "t")["f1"] == x


@pytest.mark.parametrize("body,msg", [
    ('import json; print(json.dumps({"f1": 1, "quality": 0.5}))', "missing"),
    ('import sys; sys.exit(2)', "exit code 2"),
    ('print("no json here")', "no JSON"),
    ('import json; print(json.dumps({"f1": "nan", "quality": 0.5, "f3": 1}))', "not finite"),
    ('import time; time.sleep(5)', "timed out"),
])
def test_failures_raise(tmp_path, body, msg):
    cfg = make_cfg(tmp_path, tool(tmp_path, body))
    cfg.command.timeout = 1
    with pytest.raises(EvaluationError, match=msg):
        evaluate(cfg, P, tmp_path / "t")


def test_json_file_output(tmp_path):
    args = tool(tmp_path, """
        import json, sys
        json.dump({"f1": 1, "quality": 0.5, "f3": 2}, open(sys.argv[1], "w"))
    """) + ["{trial_dir}/res.json"]
    cfg = make_cfg(tmp_path, args, parse="json_file", output_file="{trial_dir}/res.json")
    assert evaluate(cfg, P, tmp_path / "t")["f3"] == 2.0


def test_config_validation(tmp_path):
    with pytest.raises(ConfigError, match="cmaes"):
        make_cfg(tmp_path, sampler="cmaes")
    with pytest.raises(ConfigError, match="json_file"):
        make_cfg(tmp_path, parse="json_file")

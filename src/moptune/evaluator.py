"""Run the external tool for one configuration and parse its objective values."""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Dict, Mapping

from .config import Config


class EvaluationError(RuntimeError):
    """The external tool failed, timed out, or returned unusable output."""


def _fmt(v) -> str:
    # repr keeps full float precision (str() can drop digits on some values)
    return repr(float(v)) if isinstance(v, float) else str(v)


def render(template: str, values: Mapping[str, object]) -> str:
    try:
        return template.format(**{k: _fmt(v) for k, v in values.items()})
    except KeyError as e:
        raise EvaluationError(f"unknown placeholder {e} in command template {template!r}") from None


def _parse_json_obj(text: str, source: str) -> dict:
    # Accept tools that log to stdout: use the last non-empty line that parses as a JSON object.
    for line in reversed([l for l in text.splitlines() if l.strip()]):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise EvaluationError(f"no JSON object found in {source}")


def evaluate(cfg: Config, params: Mapping[str, float], trial_dir: Path, trial_number: int = -1) -> Dict[str, float]:
    """Run the command for `params`; return {objective_name: value}.

    stdout/stderr are saved in `trial_dir` for debugging. Any failure raises
    EvaluationError so the optimiser can mark the trial FAIL and move on.
    """
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    values = dict(params, trial_dir=str(trial_dir), trial_number=trial_number)
    argv = [render(a, values) for a in cfg.command.args]

    if cfg.command.workdir:
        cwd = Path(render(cfg.command.workdir, values))
        if not cwd.is_absolute():
            cwd = cfg.base_dir / cwd
    else:
        cwd = trial_dir
    env = dict(os.environ, **cfg.command.env)

    try:
        proc = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                              timeout=cfg.command.timeout)
    except subprocess.TimeoutExpired:
        raise EvaluationError(f"timed out after {cfg.command.timeout}s") from None
    except OSError as e:
        raise EvaluationError(f"could not start {argv[0]!r}: {e}") from None
    finally:
        (trial_dir / "command.txt").write_text(" ".join(argv) + "\n")

    (trial_dir / "stdout.txt").write_text(proc.stdout)
    (trial_dir / "stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-3:]
        raise EvaluationError(f"exit code {proc.returncode}: {' | '.join(tail)}")

    if cfg.command.parse == "json_stdout":
        obj = _parse_json_obj(proc.stdout, "stdout")
    else:
        out = Path(render(cfg.command.output_file, values))
        if not out.is_absolute():
            out = cwd / out
        if not out.exists():
            raise EvaluationError(f"output file {out} not found")
        obj = _parse_json_obj(out.read_text(), str(out))

    result = {}
    for name in cfg.objective_names:
        if name not in obj:
            raise EvaluationError(f"objective {name!r} missing from tool output (got keys {sorted(obj)})")
        try:
            v = float(obj[name])
        except (TypeError, ValueError):
            raise EvaluationError(f"objective {name!r} is not numeric: {obj[name]!r}") from None
        if not math.isfinite(v):
            raise EvaluationError(f"objective {name!r} is not finite: {v}")
        result[name] = v
    return result

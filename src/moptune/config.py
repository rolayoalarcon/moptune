"""Configuration: search space, objectives, external command and search settings.

A study is fully described by one YAML file so that a run is reproducible and
resumable from the file alone.
"""
from __future__ import annotations

import keyword
import math
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

SAMPLERS = ("nsga2", "nsga3", "tpe", "random", "qmc", "gp", "cmaes")
STRATEGIES = ("front", "compromise")
PARSERS = ("json_stdout", "json_file")


class ConfigError(ValueError):
    """Raised for an invalid configuration file."""


@dataclass
class Parameter:
    name: str
    low: float
    high: float
    log: bool = False

    def validate(self) -> None:
        if not self.name.isidentifier() or keyword.iskeyword(self.name):
            raise ConfigError(f"parameter name {self.name!r} must be a valid identifier")
        if not (math.isfinite(self.low) and math.isfinite(self.high)) or self.low >= self.high:
            raise ConfigError(f"parameter {self.name!r}: need finite low < high")
        if self.log and self.low <= 0:
            raise ConfigError(f"parameter {self.name!r}: log scale requires low > 0")


@dataclass
class Objective:
    name: str
    direction: str            # "minimize" or "maximize"
    ideal: float              # best possible value (reference / utopia point)
    scale: Optional[float] = None  # only needed for strategy "compromise"

    def validate(self) -> None:
        if self.direction not in ("minimize", "maximize"):
            raise ConfigError(f"objective {self.name!r}: direction must be minimize or maximize")
        if not math.isfinite(self.ideal):
            raise ConfigError(f"objective {self.name!r}: ideal must be finite")
        if self.scale is not None and not self.scale > 0:
            raise ConfigError(f"objective {self.name!r}: scale must be > 0")

    def shortfall(self, value: float) -> float:
        """Distance from the ideal in the 'bad' direction (>= 0 if ideal is truly best)."""
        return value - self.ideal if self.direction == "minimize" else self.ideal - value


@dataclass
class Command:
    args: List[str]                       # argv template with {param} placeholders
    parse: str = "json_stdout"
    output_file: Optional[str] = None     # template, for parse == json_file
    timeout: Optional[float] = None       # seconds
    workdir: Optional[str] = None         # cwd for the command (default: trial dir)
    env: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.args:
            raise ConfigError("command.args is empty")
        if self.parse not in PARSERS:
            raise ConfigError(f"command.parse must be one of {PARSERS}")
        if self.parse == "json_file" and not self.output_file:
            raise ConfigError("command.output_file is required when parse == json_file")


@dataclass
class Search:
    strategy: str = "front"
    sampler: str = "nsga2"
    n_trials: int = 500            # total COMPLETE trials (counts across resumes)
    n_jobs: int = 1                # parallel evaluations in this process
    population_size: int = 50      # NSGA-II/III
    n_startup_trials: int = 20     # TPE / GP
    seed: Optional[int] = None
    rho: float = 1e-3              # augmentation weight in augmented Chebyshev

    def validate(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ConfigError(f"search.strategy must be one of {STRATEGIES}")
        if self.sampler not in SAMPLERS:
            raise ConfigError(f"search.sampler must be one of {SAMPLERS}")
        if self.n_trials < 1 or self.n_jobs < 1 or self.population_size < 2:
            raise ConfigError("search: n_trials, n_jobs >= 1 and population_size >= 2 required")
        if self.strategy == "front" and self.sampler == "cmaes":
            raise ConfigError("cmaes is single-objective: use it only with strategy 'compromise'")


@dataclass
class Config:
    study_name: str
    parameters: List[Parameter]
    objectives: List[Objective]
    command: Command
    search: Search = field(default_factory=Search)
    output_dir: Path = Path("moptune_out")
    storage: Optional[str] = None   # optuna storage URL; default = journal file in output_dir
    base_dir: Path = Path(".")      # directory of the YAML file (relative paths resolve here)

    @property
    def param_names(self) -> List[str]:
        return [p.name for p in self.parameters]

    @property
    def objective_names(self) -> List[str]:
        return [o.name for o in self.objectives]

    def validate(self) -> None:
        for p in self.parameters:
            p.validate()
        for o in self.objectives:
            o.validate()
        self.command.validate()
        self.search.validate()
        names = self.param_names + self.objective_names
        if len(set(names)) != len(names):
            raise ConfigError("parameter and objective names must be unique")
        if len(self.objectives) < 2:
            raise ConfigError("need at least two objectives")
        reserved = {"trial_dir", "trial_number"}
        if reserved & set(self.param_names):
            raise ConfigError(f"parameter names {reserved} are reserved")
        if self.search.strategy == "compromise" and any(o.scale is None for o in self.objectives):
            raise ConfigError("strategy 'compromise' needs a 'scale' for every objective")


def _from_dict(d: Dict[str, Any], base_dir: Path) -> Config:
    try:
        params = [Parameter(name=k, low=float(v["low"]), high=float(v["high"]), log=bool(v.get("log", False)))
                  for k, v in d["parameters"].items()]
        objs = [Objective(name=k, direction=v["direction"], ideal=float(v["ideal"]),
                          scale=None if v.get("scale") is None else float(v["scale"]))
                for k, v in d["objectives"].items()]
        c = d["command"]
        args = c["args"]
        if isinstance(args, str):
            args = shlex.split(args)
        cmd = Command(args=[str(a) for a in args], parse=c.get("parse", "json_stdout"),
                      output_file=c.get("output_file"), timeout=c.get("timeout"),
                      workdir=c.get("workdir"), env={k: str(v) for k, v in (c.get("env") or {}).items()})
        search = Search(**(d.get("search") or {}))
    except KeyError as e:
        raise ConfigError(f"missing required key: {e}") from None
    except TypeError as e:
        raise ConfigError(str(e)) from None

    out = Path(d.get("output_dir", "moptune_out"))
    if not out.is_absolute():
        out = base_dir / out
    cfg = Config(study_name=d.get("study_name", "moptune"), parameters=params, objectives=objs,
                 command=cmd, search=search, output_dir=out, storage=d.get("storage"), base_dir=base_dir)
    cfg.validate()
    return cfg


def load_config(path: Union[str, Path]) -> Config:
    path = Path(path).resolve()
    with open(path) as fh:
        d = yaml.safe_load(fh)
    if not isinstance(d, dict):
        raise ConfigError("config file must contain a mapping")
    return _from_dict(d, base_dir=path.parent)


TEMPLATE = """\
# moptune configuration
study_name: my_study
output_dir: moptune_out          # study storage, per-trial logs and analysis results

parameters:                      # continuous search space
  a: {low: 0.1, high: 1.0}
  b: {low: 1.0, high: 10.0}
  c: {low: 0.01, high: 10.0, log: true}

objectives:                      # 'ideal' = best possible value (reference point)
  obj1: {direction: minimize, ideal: 0.0}
  obj2: {direction: maximize, ideal: 1.0}
  obj3: {direction: minimize, ideal: 0.0}
  # 'scale: <value>' per objective is required only for strategy: compromise

command:
  # argv list; placeholders: {<param>}, {trial_dir}, {trial_number}
  args: ["my_tool", "--a", "{a}", "--b", "{b}", "--c", "{c}"]
  parse: json_stdout             # last non-empty stdout line is a JSON object {obj1: .., ...}
  # parse: json_file
  # output_file: "{trial_dir}/result.json"
  timeout: 300                   # seconds; a timed-out trial is marked FAIL

search:
  strategy: front                # 'front' = map Pareto front; 'compromise' = target the ideal directly
  sampler: nsga2                 # nsga2 | nsga3 | tpe | random | qmc | gp (needs torch) | cmaes (compromise only)
  n_trials: 1000                 # total completed trials (resuming continues towards this)
  n_jobs: 4                      # parallel evaluations
  population_size: 50
  seed: 1
"""

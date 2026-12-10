"""Configuration: search space, objectives, external command and search settings.

A study is fully described by one YAML file so that a run is reproducible and
resumable from the file alone.
"""
from __future__ import annotations

import keyword
import math
import shlex
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

SAMPLERS = ("nsga2", "nsga3", "tpe", "random", "qmc", "gp", "cmaes")
STRATEGIES = ("front", "compromise")
PARSERS = ("json_stdout", "json_file")
PARAM_TYPES = ("float", "int")
SELECTION_METRICS = ("augCheb", "L1", "L2")


class ConfigError(ValueError):
    """Raised for an invalid configuration file."""


def _decimals(x: float) -> int:
    """Number of decimal places in the shortest repr of x (0.05 -> 2, 1e-4 -> 4, 3.0 -> 0)."""
    e = Decimal(repr(float(x))).normalize().as_tuple().exponent
    return max(0, -int(e))


@dataclass
class Parameter:
    """One search dimension.

    type 'float' without step : continuous on [low, high] (optionally log-scaled).
    type 'float' with step    : discrete grid low, low + step, ..., high (ordered, numeric).
    type 'int'                : integers low, low + step, ..., high (step defaults to 1).
    Discrete parameters stay ordered numeric dimensions (not categorical), so every
    sampler can still exploit "3 is between 2 and 4".
    """
    name: str
    low: float
    high: float
    log: bool = False
    type: str = "float"
    step: Optional[float] = None

    @property
    def discrete(self) -> bool:
        return self.type == "int" or self.step is not None

    def validate(self) -> None:
        if not self.name.isidentifier() or keyword.iskeyword(self.name):
            raise ConfigError(f"parameter name {self.name!r} must be a valid identifier")
        if self.type not in PARAM_TYPES:
            raise ConfigError(f"parameter {self.name!r}: type must be one of {PARAM_TYPES}")
        if not (math.isfinite(self.low) and math.isfinite(self.high)) or self.low >= self.high:
            raise ConfigError(f"parameter {self.name!r}: need finite low < high")
        if self.log and self.low <= 0:
            raise ConfigError(f"parameter {self.name!r}: log scale requires low > 0")
        if self.step is not None:
            if not (math.isfinite(self.step) and self.step > 0):
                raise ConfigError(f"parameter {self.name!r}: step must be > 0")
            if self.log:
                raise ConfigError(f"parameter {self.name!r}: log and step cannot be combined")
        if self.type == "int":
            vals = [self.low, self.high] + ([self.step] if self.step is not None else [])
            if any(v != int(v) for v in vals):
                raise ConfigError(f"parameter {self.name!r}: int parameters need integer low/high/step")
        if self.step is not None:
            k = (self.high - self.low) / self.step
            if abs(k - round(k)) > 1e-9:
                raise ConfigError(f"parameter {self.name!r}: high - low must be a multiple of step")

    def distribution(self):
        from optuna.distributions import FloatDistribution, IntDistribution
        if self.type == "int":
            return IntDistribution(int(self.low), int(self.high), log=self.log, step=int(self.step or 1))
        return FloatDistribution(self.low, self.high, log=self.log, step=self.step)

    def suggest(self, trial):
        """Sample this parameter in an optuna trial; returns the clean value passed to the tool."""
        if self.type == "int":
            return trial.suggest_int(self.name, int(self.low), int(self.high),
                                     step=int(self.step or 1), log=self.log)
        return self.clean(trial.suggest_float(self.name, self.low, self.high, step=self.step, log=self.log))

    def clean(self, v):
        """Exact grid value for discrete parameters (int, or float without round-off such as
        0.30000000000000004); continuous values are returned unchanged as float."""
        if self.type == "int":
            return int(round(float(v)))
        v = float(v)
        if self.step is None:
            return v
        k = round((v - self.low) / self.step)
        return round(self.low + k * self.step, max(_decimals(self.low), _decimals(self.step)))

    def contains(self, v: float) -> bool:
        """Is v inside [low, high] and (for discrete parameters) on the grid?"""
        v = float(v)
        if not (math.isfinite(v) and self.low <= v <= self.high):
            return False
        if not self.discrete:
            return True
        k = (v - self.low) / (self.step or 1)
        return abs(k - round(k)) < 1e-8


@dataclass
class Objective:
    name: str
    direction: str            # "minimize" or "maximize"
    ideal: float              # best possible value (reference / utopia point)
    scale: Optional[float] = None  # only needed for strategy "compromise"
    weight: float = 1.0            # relative importance in the compromise selection

    def validate(self) -> None:
        if self.direction not in ("minimize", "maximize"):
            raise ConfigError(f"objective {self.name!r}: direction must be minimize or maximize")
        if not math.isfinite(self.ideal):
            raise ConfigError(f"objective {self.name!r}: ideal must be finite")
        if self.scale is not None and not self.scale > 0:
            raise ConfigError(f"objective {self.name!r}: scale must be > 0")
        if not (math.isfinite(self.weight) and self.weight > 0):
            raise ConfigError(f"objective {self.name!r}: weight must be > 0")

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
    deterministic: bool = False           # same parameters -> same result: reuse instead of re-running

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
    selection_metric: str = "augCheb"   # compromise score: augCheb | L1 | L2

    def validate(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ConfigError(f"search.strategy must be one of {STRATEGIES}")
        if self.sampler not in SAMPLERS:
            raise ConfigError(f"search.sampler must be one of {SAMPLERS}")
        if self.selection_metric not in SELECTION_METRICS:
            raise ConfigError(f"search.selection_metric must be one of {SELECTION_METRICS}")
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

    @property
    def weights(self) -> List[float]:
        """Objective weights rescaled to mean 1 (equal weights -> all 1), so scores and the
        near-optimal tolerance stay on the same scale whatever the absolute weight values."""
        w = [o.weight for o in self.objectives]
        return [x * len(w) / sum(w) for x in w]

    @property
    def equal_weights(self) -> bool:
        return len({o.weight for o in self.objectives}) == 1

    @property
    def selection_tag(self) -> str:
        """Suffix identifying how a compromise is scored: weights and metric
        ('' for equal weights and augCheb, else e.g. '_w2-1', '_L1' or '_w2-1_L1')."""
        m = self.search.selection_metric
        return self.weights_tag + ("" if m == "augCheb" else f"_{m}")

    @property
    def weights_tag(self) -> str:
        """'' for equal weights, else e.g. '_w2-1' (weights relative to the smallest)."""
        if self.equal_weights:
            return ""
        m = min(o.weight for o in self.objectives)
        return "_w" + "-".join(f"{o.weight / m:.4g}" for o in self.objectives)

    def set_weights(self, weights: Dict[str, float]) -> None:
        """Override objective weights, e.g. from the command line."""
        unknown = set(weights) - set(self.objective_names)
        if unknown:
            raise ConfigError(f"unknown objective(s) in weights: {sorted(unknown)}")
        for o in self.objectives:
            if o.name in weights:
                o.weight = float(weights[o.name])
            o.validate()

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
        params = [Parameter(name=k, low=float(v["low"]), high=float(v["high"]), log=bool(v.get("log", False)),
                            type=str(v.get("type", "float")),
                            step=None if v.get("step") is None else float(v["step"]))
                  for k, v in d["parameters"].items()]
        objs = [Objective(name=k, direction=v["direction"], ideal=float(v["ideal"]),
                          scale=None if v.get("scale") is None else float(v["scale"]),
                          weight=float(v.get("weight", 1.0)))
                for k, v in d["objectives"].items()]
        c = d["command"]
        args = c["args"]
        if isinstance(args, str):
            args = shlex.split(args)
        cmd = Command(args=[str(a) for a in args], parse=c.get("parse", "json_stdout"),
                      output_file=c.get("output_file"), timeout=c.get("timeout"),
                      workdir=c.get("workdir"), env={k: str(v) for k, v in (c.get("env") or {}).items()},
                      deterministic=bool(c.get("deterministic", False)))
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

parameters:
  a: {low: 0.1, high: 1.0}                  # continuous
  b: {low: 1.0, high: 10.0, step: 0.5}      # discrete grid 1.0, 1.5, ..., 10.0
  c: {low: 0.01, high: 10.0, log: true}     # continuous, log-scaled
  k: {type: int, low: 2, high: 50}          # integers 2..50 (optional step; log: true allowed)

objectives:                      # 'ideal' = best possible value (reference point)
  obj1: {direction: minimize, ideal: 0.0}
  obj2: {direction: maximize, ideal: 1.0}
  obj3: {direction: minimize, ideal: 0.0}
  # 'scale: <value>' per objective is required only for strategy: compromise
  # 'weight: <value>' (default 1) makes an objective count more in the compromise selection,
  # e.g. weight: 2 on obj1 = obj1's trade-off range counts twice as much as the others'

command:
  # argv list; placeholders: {<param>}, {trial_dir}, {trial_number}
  args: ["my_tool", "--a", "{a}", "--b", "{b}", "--c", "{c}", "--k", "{k}"]
  parse: json_stdout             # last non-empty stdout line is a JSON object {obj1: .., ...}
  # parse: json_file
  # output_file: "{trial_dir}/result.json"
  timeout: 300                   # seconds; a timed-out trial is marked FAIL
  deterministic: false           # true if the same parameters always give the same result:
                                 # repeated configurations then reuse the stored result

search:
  strategy: front                # 'front' = map Pareto front; 'compromise' = target the ideal directly
  sampler: nsga2                 # nsga2 | nsga3 | tpe | random | qmc | gp (needs torch) | cmaes (compromise only)
  n_trials: 1000                 # total completed trials (resuming continues towards this)
  n_jobs: 4                      # parallel evaluations
  population_size: 50
  seed: 1
  # selection_metric: augCheb    # how the single recommended compromise is scored:
                                 # augCheb (default) | L1 (weighted sum) | L2
"""

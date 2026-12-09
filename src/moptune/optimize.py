"""Build/resume an Optuna study and drive the external tool."""
from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
from optuna.distributions import BaseDistribution
from optuna.trial import TrialState

from .config import Config
from .evaluator import EvaluationError, evaluate

log = logging.getLogger("moptune")

OBJ_ATTR = "objectives"   # raw objective values are always stored here (both strategies)
SRC_ATTR = "source"       # "search" or "import"


def distributions(cfg: Config) -> Dict[str, BaseDistribution]:
    return {p.name: p.distribution() for p in cfg.parameters}


def suggest_all(cfg: Config, trial: optuna.Trial) -> Dict[str, object]:
    return {p.name: p.suggest(trial) for p in cfg.parameters}


def clean_params(cfg: Config, row) -> Dict[str, object]:
    """Parameter values from a table row / dict, snapped to each parameter's exact grid."""
    return {p.name: p.clean(row[p.name]) for p in cfg.parameters}


def _has_discrete(cfg: Config) -> bool:
    return any(p.discrete for p in cfg.parameters)


def compromise_score(cfg: Config, objectives: Dict[str, float]) -> float:
    """Augmented Chebyshev distance to the ideal using fixed, user-given scales.

    Used as the single search objective when strategy == 'compromise'.
    """
    z = [o.shortfall(objectives[o.name]) / o.scale for o in cfg.objectives]
    return max(z) + cfg.search.rho * sum(z)


def make_sampler(cfg: Config) -> optuna.samplers.BaseSampler:
    s = cfg.search
    if s.sampler == "nsga2":
        return optuna.samplers.NSGAIISampler(population_size=s.population_size, seed=s.seed)
    if s.sampler == "nsga3":
        return optuna.samplers.NSGAIIISampler(population_size=s.population_size, seed=s.seed)
    if s.sampler == "tpe":
        return optuna.samplers.TPESampler(n_startup_trials=s.n_startup_trials, seed=s.seed, multivariate=True)
    if s.sampler == "random":
        return optuna.samplers.RandomSampler(seed=s.seed)
    if s.sampler == "qmc":
        return optuna.samplers.QMCSampler(qmc_type="sobol", scramble=True, seed=s.seed)
    if s.sampler == "gp":
        try:
            import torch  # noqa: F401
        except ImportError:
            raise RuntimeError("sampler 'gp' needs PyTorch: pip install 'moptune[gp]'") from None
        return optuna.samplers.GPSampler(seed=s.seed, n_startup_trials=s.n_startup_trials,
                                         deterministic_objective=True)
    if s.sampler == "cmaes":
        # CMA-ES with margin keeps discrete dimensions from collapsing onto a single value
        return optuna.samplers.CmaEsSampler(seed=s.seed, with_margin=_has_discrete(cfg))
    raise ValueError(s.sampler)


def make_storage(cfg: Config):
    if cfg.storage:
        return cfg.storage
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    # Journal file: safe for several threads *and* several processes on one filesystem,
    # so you can also launch extra `moptune run` workers in parallel.
    return JournalStorage(JournalFileBackend(str(cfg.output_dir / "study.journal")))


def load_study(cfg: Config, create: bool = True) -> optuna.Study:
    directions = ([o.direction for o in cfg.objectives] if cfg.search.strategy == "front" else ["minimize"])
    storage = make_storage(cfg)
    if create:
        study = optuna.create_study(study_name=cfg.study_name, storage=storage, directions=directions,
                                    sampler=make_sampler(cfg), load_if_exists=True)
    else:
        study = optuna.load_study(study_name=cfg.study_name, storage=storage, sampler=make_sampler(cfg))
    stored = study.user_attrs.get("moptune")
    spec = {"strategy": cfg.search.strategy, "parameters": cfg.param_names, "objectives": cfg.objective_names}
    ints = [p.name for p in cfg.parameters if p.type == "int"]
    if ints:   # only recorded when present, so studies made before int support still match
        spec["int_parameters"] = ints
    if stored is None:
        study.set_user_attr("moptune", spec)
    elif stored != spec:
        raise RuntimeError(f"existing study {cfg.study_name!r} was created with a different setup "
                           f"({stored}); use a new study_name or output_dir")
    return study


def _make_objective(cfg: Config):
    trials_root = cfg.output_dir / "trials"

    def objective(trial: optuna.Trial):
        params = suggest_all(cfg, trial)
        tdir = trials_root / f"{trial.number:06d}"
        try:
            obj = evaluate(cfg, params, tdir, trial.number)
        except EvaluationError as e:
            trial.set_user_attr("error", str(e))
            log.warning("trial %d failed: %s", trial.number, e)
            raise
        trial.set_user_attr(OBJ_ATTR, obj)
        trial.set_user_attr(SRC_ATTR, "search")
        if cfg.search.strategy == "compromise":
            return compromise_score(cfg, obj)
        return [obj[n] for n in cfg.objective_names]

    return objective


def n_complete(study: optuna.Study) -> int:
    return len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))


def _n_failed(study: optuna.Study) -> int:
    return len(study.get_trials(deepcopy=False, states=(TrialState.FAIL,)))


def optimize_until(study: optuna.Study, objective, target: int, n_jobs: int,
                   show_progress_bar: bool = False) -> None:
    """Evaluate until `target` COMPLETE trials exist, launching no more trials than needed.

    Each round asks Optuna for exactly the number of trials still missing (Optuna then
    launches exactly that many), with at most that many in parallel; failed trials are
    topped up in the next round. Without this, Optuna keeps `n_jobs` trials in flight
    and replaces each finished one until the target is reached, i.e. up to
    target + n_jobs - 1 tool runs. MaxTrialsCallback additionally stops a round early when
    other processes working on the same study bring it to the target.
    Raises RuntimeError if many consecutive trials fail (e.g. a broken command), instead
    of retrying forever.
    """
    max_consecutive_fail = max(20, 2 * n_jobs)
    consecutive_fail = 0
    while True:
        remaining = target - n_complete(study)
        if remaining <= 0:
            return
        before_c, before_f = n_complete(study), _n_failed(study)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            warnings.simplefilter("ignore", FutureWarning)
            study.optimize(objective, n_trials=remaining, n_jobs=min(n_jobs, remaining),
                           catch=(EvaluationError,),
                           callbacks=[optuna.study.MaxTrialsCallback(target, states=(TrialState.COMPLETE,))],
                           show_progress_bar=show_progress_bar)
        gained, failed = n_complete(study) - before_c, _n_failed(study) - before_f
        consecutive_fail = 0 if gained > 0 else consecutive_fail + failed
        if consecutive_fail >= max_consecutive_fail:
            raise RuntimeError(f"{consecutive_fail} trials in a row failed; check the command and the "
                               f"stderr.txt files in the trial directories under {study.study_name!r}'s output_dir")


def run(cfg: Config, n_trials: Optional[int] = None, n_jobs: Optional[int] = None,
        show_progress_bar: bool = False) -> optuna.Study:
    """Run (or resume) the search until `n_trials` COMPLETE trials exist in the study."""
    target = n_trials or cfg.search.n_trials
    jobs = n_jobs or cfg.search.n_jobs
    study = load_study(cfg)
    done = n_complete(study)
    if done >= target:
        log.info("study already has %d complete trials (target %d)", done, target)
        return study
    log.info("running: %d complete, target %d, %d parallel job(s)", done, target, jobs)
    optimize_until(study, _make_objective(cfg), target, jobs, show_progress_bar)
    return study


def import_results(cfg: Config, table: pd.DataFrame) -> int:
    """Add already-evaluated configurations (e.g. an earlier grid) as COMPLETE trials.

    The table needs one column per parameter and per objective. Rows with
    out-of-bounds or off-grid parameters (for int / stepped parameters) or
    non-finite objectives are skipped.
    Note: imported trials are used by TPE/GP/random and by the analysis, but
    NSGA-II/III only breed from their own generations.
    """
    missing = [c for c in cfg.param_names + cfg.objective_names if c not in table.columns]
    if missing:
        raise ValueError(f"columns missing from table: {missing}")
    study = load_study(cfg)
    dists = distributions(cfg)
    added = 0
    for _, row in table.iterrows():
        raw = {n: row[n] for n in cfg.param_names}
        obj = {n: float(row[n]) for n in cfg.objective_names}
        if not all(p.contains(raw[p.name]) for p in cfg.parameters):
            log.warning("skipping row with out-of-bounds or off-grid parameters: %s", raw)
            continue
        params = clean_params(cfg, raw)
        if not all(math.isfinite(v) for v in obj.values()):
            log.warning("skipping row with non-finite objectives: %s", obj)
            continue
        value = compromise_score(cfg, obj) if cfg.search.strategy == "compromise" else None
        values = None if value is not None else [obj[n] for n in cfg.objective_names]
        study.add_trial(optuna.trial.create_trial(
            params=params, distributions=dists, value=value, values=values,
            user_attrs={OBJ_ATTR: obj, SRC_ATTR: "import"}))
        added += 1
    return added


# ------------------------------------------------------------------ refine stage

def refine_study_name(cfg: Config) -> str:
    return f"{cfg.study_name}__refine"


def _study_exists(storage, name: str) -> bool:
    return name in optuna.get_all_study_names(storage=storage)


def refine(cfg: Config, n_trials: int = 200, n_jobs: Optional[int] = None, sampler: str = "cmaes",
           show_progress_bar: bool = False) -> optuna.Study:
    """Stage 2: focused search for the best compromise.

    The normalisation (empirical ideal and nadir of the current Pareto front) is
    frozen from the stage-1 trials, and a single-objective sampler minimises the
    augmented Chebyshev distance, warm-started at the current best compromise.
    `n_trials` counts refine trials only; calling again resumes towards it.
    """
    from .analysis import normalise, pareto_mask, shortfalls   # local import: avoid cycle

    storage = make_storage(cfg)
    name = refine_study_name(cfg)
    base = trials_frame(cfg, load_study(cfg, create=False), stage="front")
    if len(base) < 2:
        raise RuntimeError("run the front search first (moptune run)")
    D = shortfalls(cfg, base)

    if _study_exists(storage, name):
        study = optuna.load_study(study_name=name, storage=storage)
        lo, rng = study.user_attrs["lo"], study.user_attrs["rng"]
    else:
        N, lo_a, hi_a = normalise(D, pareto_mask(D))
        lo = lo_a.tolist(); rng = np.where(hi_a > lo_a, hi_a - lo_a, 1.0).tolist()
        study = optuna.create_study(study_name=name, storage=storage, direction="minimize")
        study.set_user_attr("lo", lo); study.set_user_attr("rng", rng)

    # stage-1 trials scored with the frozen normalisation
    Z = (D - np.array(lo)) / np.array(rng)
    base_score = Z.max(axis=1) + cfg.search.rho * Z.sum(axis=1)
    dists = distributions(cfg)
    s = cfg.search
    if sampler == "cmaes":
        # WS-CMA-ES: initial mean/covariance estimated from the best-scoring stage-1 trials
        source = [optuna.trial.create_trial(params=clean_params(cfg, r), distributions=dists, value=float(v))
                  for (_, r), v in zip(base.iterrows(), base_score)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            smp = optuna.samplers.CmaEsSampler(source_trials=source, seed=s.seed, n_startup_trials=0,
                                               warn_independent_sampling=False,
                                               with_margin=_has_discrete(cfg))
    elif sampler == "tpe":
        smp = optuna.samplers.TPESampler(seed=s.seed, multivariate=True, n_startup_trials=10)
        if len(study.trials) == 0:
            best = base.iloc[int(np.argmin(base_score))]
            study.enqueue_trial(clean_params(cfg, best))
    else:
        raise ValueError("refine sampler must be 'cmaes' or 'tpe'")
    study.sampler = smp

    lo_v, rng_v = np.array(lo), np.array(rng)
    trials_root = cfg.output_dir / "trials_refine"

    def objective(trial: optuna.Trial):
        params = suggest_all(cfg, trial)
        try:
            obj = evaluate(cfg, params, trials_root / f"{trial.number:06d}", trial.number)
        except EvaluationError as e:
            trial.set_user_attr("error", str(e))
            log.warning("refine trial %d failed: %s", trial.number, e)
            raise
        trial.set_user_attr(OBJ_ATTR, obj)
        trial.set_user_attr(SRC_ATTR, "search")
        d = np.array([o.shortfall(obj[o.name]) for o in cfg.objectives])
        z = (d - lo_v) / rng_v
        return float(z.max() + s.rho * z.sum())

    optimize_until(study, objective, n_trials, n_jobs or s.n_jobs, show_progress_bar)
    return study


# ------------------------------------------------------------------ trial tables

STAGE_ORDER = {"import": 0, "front": 1, "refine": 2}


def trials_frame(cfg: Config, study: optuna.Study, stage: str = "front") -> pd.DataFrame:
    """One row per COMPLETE trial: uid, stage, trial number, parameters, raw objectives."""
    rows: List[dict] = []
    for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
        obj = t.user_attrs.get(OBJ_ATTR)
        if obj is None:
            continue
        st = "import" if t.user_attrs.get(SRC_ATTR) == "import" else stage
        rows.append({"uid": f"{st}-{t.number}", "stage": st, "trial": t.number,
                     **clean_params(cfg, t.params),
                     **{n: obj[n] for n in cfg.objective_names}})
    cols = ["uid", "stage", "trial"] + cfg.param_names + cfg.objective_names
    return pd.DataFrame(rows, columns=cols)


def all_trials(cfg: Config) -> pd.DataFrame:
    """Imported + front-search + refine trials, in the order they were obtained ('seq')."""
    storage = make_storage(cfg)
    frames = [trials_frame(cfg, load_study(cfg, create=False), stage="front")]
    if _study_exists(storage, refine_study_name(cfg)):
        rs = optuna.load_study(study_name=refine_study_name(cfg), storage=storage)
        frames.append(trials_frame(cfg, rs, stage="refine"))
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["stage", "trial"], key=lambda s: s.map(STAGE_ORDER) if s.name == "stage" else s)
    df = df.reset_index(drop=True)
    df.insert(0, "seq", np.arange(len(df)))
    return df

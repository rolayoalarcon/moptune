"""Decision analysis: Pareto front, normalisation, compromise selection, robustness.

All computations work on *shortfalls* d_i = distance from the ideal value in the
bad direction, so every objective is "lower is better" and the ideal is 0.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import Config

METRICS = ("augCheb", "L2", "L1")
METRIC_LABELS = {"augCheb": "augmented Chebyshev distance", "L1": "weighted sum (L1)",
                 "L2": "weighted Euclidean distance (L2)"}


# ---------------------------------------------------------------- core maths

def shortfalls(cfg: Config, df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        (df[o.name] - o.ideal) if o.direction == "minimize" else (o.ideal - df[o.name])
        for o in cfg.objectives
    ]).astype(float)


def pareto_mask(D: np.ndarray) -> np.ndarray:
    """Non-dominated rows of D (minimisation). O(n * |front| * k).

    Sorting by row sum guarantees that no later point can dominate an earlier
    one (domination implies a strictly smaller sum), so the front only grows.
    Exact duplicates are all kept.
    """
    D = np.asarray(D, float)
    n = D.shape[0]
    order = np.argsort(D.sum(axis=1), kind="stable")
    front: list = []
    keep = np.zeros(n, bool)
    for i in order:
        x = D[i]
        if front:
            F = D[front]
            if np.any(np.all(F <= x, axis=1) & np.any(F < x, axis=1)):
                continue
        front.append(i)
        keep[i] = True
    return keep


def normalise(D: np.ndarray, front: np.ndarray):
    """Scale each objective to [0, 1] over the Pareto front (empirical ideal -> 0, nadir -> 1).

    Equal weights then mean 'each objective's achievable trade-off range counts
    equally'. Points off the front can exceed 1.
    """
    F = D[front]
    lo, hi = F.min(axis=0), F.max(axis=0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    return (D - lo) / rng, lo, hi


def scores(N: np.ndarray, weights: Optional[np.ndarray] = None, rho: float = 1e-3) -> Dict[str, np.ndarray]:
    w = np.ones(N.shape[1]) if weights is None else np.asarray(weights, float)
    W = N * w
    l1 = W.sum(axis=1)
    return {"augCheb": W.max(axis=1) + rho * l1,
            "L2": np.sqrt((w * N ** 2).sum(axis=1)),
            "L1": l1}


def weight_stability(N_front: np.ndarray, concentration: float = 10.0, n_draws: int = 5000,
                     rho: float = 1e-3, seed: Optional[int] = 0,
                     weights: Optional[np.ndarray] = None, metric: str = "augCheb") -> np.ndarray:
    """P(best) for each front point when the weights are perturbed around `weights`.

    Weights are drawn as k * Dirichlet(concentration * k * p), p = weights / sum(weights),
    so their mean is the given weights (equal weights if None) rescaled to mean 1.
    With equal weights this is Dirichlet(concentration, ..., concentration):
    concentration 10 -> each weight has SD ~25 % of its mean (for 3 objectives);
    concentration 1   -> uniform over all weightings.
    """
    rng = np.random.default_rng(seed)
    k = N_front.shape[1]
    p = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, float) / np.sum(weights)
    W = rng.dirichlet(concentration * k * p, size=n_draws) * k     # (draws, k)
    # scores for all draws at once: (draws, points); same formulas as scores()
    WN = W[:, None, :] * N_front[None, :, :]
    if metric == "augCheb":
        S = WN.max(axis=2) + rho * WN.sum(axis=2)
    elif metric == "L1":
        S = WN.sum(axis=2)
    elif metric == "L2":
        S = np.sqrt((WN * N_front[None, :, :]).sum(axis=2))
    else:
        raise ValueError(metric)
    winners = S.argmin(axis=1)
    return np.bincount(winners, minlength=N_front.shape[0]) / n_draws


def hypervolume(N: np.ndarray, ref: float = 1.1) -> float:
    """Hypervolume dominated by points N (normalised shortfalls) w.r.t. reference ref*1."""
    P = N[np.all(N < ref, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[pareto_mask(P)]
    try:
        from optuna._hypervolume import compute_hypervolume   # exact WFG
        return float(compute_hypervolume(P, np.full(P.shape[1], ref), assume_pareto=True))
    except Exception:  # pragma: no cover - private API fallback: Monte Carlo
        rng = np.random.default_rng(0)
        U = rng.uniform(0, ref, size=(200_000, P.shape[1]))
        dom = np.zeros(len(U), bool)
        for p in P:
            dom |= np.all(U >= p, axis=1)
        return float(dom.mean() * ref ** P.shape[1])


# ---------------------------------------------------------------- full analysis

@dataclass
class Analysis:
    table: pd.DataFrame                 # all complete trials + shortfalls, normalised values, scores
    front: pd.DataFrame                 # Pareto-optimal subset, sorted by augCheb
    near_optimal: pd.DataFrame          # front points within `tol` of the best augCheb
    recommendation: Dict                # best configuration + robustness summaries
    stability: pd.DataFrame             # P(best) per front point under perturbed weights
    convergence: pd.DataFrame           # best score and hypervolume vs. number of trials
    lo: np.ndarray = field(repr=False, default=None)
    hi: np.ndarray = field(repr=False, default=None)

    def save(self, outdir: Path) -> None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(outdir / "trials.csv", index=False)
        self.front.to_csv(outdir / "pareto_front.csv", index=False)
        self.near_optimal.to_csv(outdir / "near_optimal.csv", index=False)
        self.stability.to_csv(outdir / "weight_stability.csv", index=False)
        self.convergence.to_csv(outdir / "convergence.csv", index=False)
        (outdir / "recommendation.json").write_text(json.dumps(self.recommendation, indent=2))


def _wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, q)])


def analyse(cfg: Config, df: pd.DataFrame, concentration: float = 10.0, n_draws: int = 5000,
            tol: float = 0.02, seed: Optional[int] = 0) -> Analysis:
    """Full decision analysis on a trial table (columns: uid, seq, parameters, objectives).

    tol: near-optimal tolerance in normalised units, i.e. a fraction of each
         objective's trade-off range on the front (0.02 = 2 %).
    """
    if len(df) == 0:
        raise ValueError("no complete trials to analyse")
    df = df.reset_index(drop=True)
    if "uid" not in df.columns:
        df = df.assign(uid=[f"row-{i}" for i in range(len(df))])
    if "seq" not in df.columns:
        df = df.assign(seq=np.arange(len(df)))
    names, pnames = cfg.objective_names, cfg.param_names
    D = shortfalls(cfg, df)
    if np.any(D < -1e-12):
        bad = [names[j] for j in np.where((D < -1e-12).any(axis=0))[0]]
        warnings.warn(f"some trials beat the stated ideal for {bad}; check 'ideal' values")
    mask = pareto_mask(D)
    N, lo, hi = normalise(D, mask)
    rho = cfg.search.rho
    w = np.array(cfg.weights)
    S = scores(N, weights=w, rho=rho)

    table = df.copy()
    for j, n in enumerate(names):
        table[f"d_{n}"] = D[:, j]
        table[f"n_{n}"] = N[:, j]
    table["pareto"] = mask
    for m, v in S.items():
        table[m] = v
    metric = cfg.search.selection_metric
    front = table[table["pareto"]].sort_values(metric, kind="stable").reset_index(drop=True)
    best_aug = float(front["augCheb"].min())
    best_score = float(front[metric].iloc[0])

    def row_summary(r: pd.Series) -> Dict:
        return {"uid": str(r["uid"]),
                "parameters": {q.name: q.clean(r[q.name]) for q in cfg.parameters},
                "objectives": {n: float(r[n]) for n in names},
                "shortfall_from_ideal": {n: float(r[f"d_{n}"]) for n in names},
                "normalised_shortfall": {n: float(r[f"n_{n}"]) for n in names},
                "scores": {m: float(r[m]) for m in METRICS}}

    per_metric = {m: row_summary(front.loc[front[m].idxmin()]) for m in METRICS}
    per_metric[metric] = row_summary(front.iloc[0])   # same score; keep the reported winner consistent
    # how much worse (in augCheb) is each metric's winner than the augCheb winner?
    gaps = {m: per_metric[m]["scores"]["augCheb"] - best_aug for m in METRICS}
    # ... and in the selection metric, than the selected configuration
    sel_gaps = {m: per_metric[m]["scores"][metric] - best_score for m in METRICS}

    # near-optimal set: what you lose by picking any of these is <= tol (in the selection metric)
    near = front[front[metric] <= best_score + tol].reset_index(drop=True)

    # robustness to the 'equal importance' assumption
    Nf = front[[f"n_{n}" for n in names]].to_numpy()
    p = weight_stability(Nf, concentration=concentration, n_draws=n_draws, rho=rho, seed=seed, weights=w,
                         metric=metric)
    stab = front[["uid"] + pnames + names].copy()
    stab["p_best"] = p
    stab = stab[stab["p_best"] > 0].sort_values("p_best", ascending=False).reset_index(drop=True)
    wins = stab["p_best"].to_numpy()

    def ranges(frame: pd.DataFrame, w: Optional[np.ndarray] = None, cols=None) -> Dict:
        out = {}
        for c in cols:
            x = frame[c].to_numpy(float)
            if w is None:
                out[c] = [float(x.min()), float(x.max())]
            else:
                out[c] = [_wquantile(x, w, 0.05), _wquantile(x, w, 0.95)]
        return out

    # the selected point is a corner of the front: best on the front for some objective
    corner = bool(len(front) > 2 and np.any(front.loc[0, [f"n_{n}" for n in names]].to_numpy(float) <= 1e-12))
    rec = {
        "selection_metric": metric,
        "weights": dict(zip(names, map(float, w))),
        "best": per_metric[metric],
        "best_is_front_corner": corner,
        "winner_by_metric": {m: per_metric[m]["uid"] for m in METRICS},
        "augCheb_gap_of_other_metric_winners": gaps,
        "selection_metric_gap_of_other_metric_winners": sel_gaps,
        "near_optimal": {
            "tolerance": tol,
            "n": int(len(near)),
            "parameter_range": ranges(near, cols=pnames),
            "objective_range": ranges(near, cols=names),
        },
        "weight_perturbation": {
            "dirichlet_concentration": concentration,
            "p_best_of_recommended": float(p[0]),
            "n_distinct_winners": int(len(stab)),
            "parameter_range_90pct": ranges(stab, wins, pnames),
            "objective_range_90pct": ranges(stab, wins, names),
        },
        "n_complete_trials": int(len(df)),
        "n_pareto": int(mask.sum()),
        "normalisation": {"empirical_ideal_shortfall": dict(zip(names, map(float, lo))),
                          "nadir_shortfall": dict(zip(names, map(float, hi)))},
        "per_metric": per_metric,
    }

    conv = convergence(N, S[metric], df["seq"].to_numpy(), name=metric)
    return Analysis(table=table, front=front, near_optimal=near, recommendation=rec,
                    stability=stab, convergence=conv, lo=lo, hi=hi)


def convergence(N: np.ndarray, aug: np.ndarray, order_key: np.ndarray, n_points: int = 60,
                name: str = "augCheb") -> pd.DataFrame:
    """Best compromise score and hypervolume as trials accumulate (final normalisation).

    A plateau in both says more trials are unlikely to change the answer.
    """
    order = np.argsort(order_key, kind="stable")
    Ns, a = N[order], aug[order]
    n = len(a)
    ks = np.unique(np.linspace(1, n, min(n, n_points)).round().astype(int))
    best = np.minimum.accumulate(a)
    rows = [{"n_trials": int(k), f"best_{name}": float(best[k - 1]), "hypervolume": hypervolume(Ns[:k])}
            for k in ks]
    return pd.DataFrame(rows)

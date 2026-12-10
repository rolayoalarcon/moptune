# moptune

Multi-objective hyperparameter optimisation of an **external tool**, with a
principled way to pick **one** configuration: the best compromise relative to a
known ideal (reference) point.

```
moptune init                      # write a template config
moptune run      config.yaml      # stage 1: map the Pareto front (NSGA-II), resumable
moptune refine   config.yaml      # stage 2: focused search for the best compromise (WS-CMA-ES)
moptune analyze  config.yaml      # front, recommendation, robustness, plots, CSVs
moptune import   config.yaml grid.csv   # optional: add configurations you already evaluated
```

Install: `pip install -e .` (add `[gp]` for the Gaussian-process sampler, `[test]` for pytest).
Try it: `cd examples && moptune run dtlz2.yaml && moptune refine dtlz2.yaml && moptune analyze dtlz2.yaml`.

## Examples

Both examples use a small simulated tool, so they run anywhere in well under a minute.

**`examples/arraylib_sim.yaml`: two objectives, three hyperparameters.** A simulated
arrayed mutant library: 94 known mutants in 384 wells, with uneven sequencing depth,
cross-talk into wrong wells (sometimes stronger than the true well), contaminant
barcodes and stray background reads. Three settings decide in which wells each
barcode is called:

| hyperparameter | type | meaning |
|---|---|---|
| `global_thr` | int, 5–500, log scale | a well needs at least this many reads |
| `local_thr` | float, 0–1 | ... and at least this fraction of the barcode's best well |
| `max_wells` | int, 1–8 | barcodes called in more wells are dropped as unresolvable |

The two objectives pull in opposite directions: maximise `num_matches` (mutants called
in their true well, ideal 94) and minimise `num_multiple_assignments` (barcodes called
in more than one well, ideal 0). Each hyperparameter trades them differently.
`global_thr` drops weak wells and shallow mutants with them; `local_thr` drops wells
that are weak relative to the barcode's best one; `max_wells` gives up on ambiguous
barcodes entirely. The tool is deterministic, so the config sets `deterministic: true`.

```
cd examples
moptune run arraylib_sim.yaml                              # 400 evaluations, ~20 s
moptune refine arraylib_sim.yaml --n-trials 100
moptune analyze arraylib_sim.yaml                          # equal weights
moptune analyze arraylib_sim.yaml --weight num_matches=2   # prefer more matches
```

The exact Pareto front of this toy problem is known from a brute-force sweep: it runs
from (94 matches, 98 multiple assignments) to (43, 0). With 500 evaluations, moptune's
front lies within 1–3 multiple assignments of it over most of its length, but further
off at the extreme corners: NSGA-II spreads its effort along the whole front, not into
its ends.

**`examples/dtlz2.yaml`: three objectives, three continuous parameters.** The DTLZ2
benchmark (true front: a sphere octant), with 2 % simulated crashes. Useful for checking
that the method finds the known balanced compromise; see the method section below.

## The tool contract

moptune runs your tool once per configuration, as an argv list (no shell), with
placeholders `{<param>}`, `{trial_dir}`, `{trial_number}`:

```yaml
command:
  args: ["my_tool", "--a", "{a}", "--b", "{b}", "--out", "{trial_dir}/res.json"]
  parse: json_stdout          # last non-empty stdout line is {"obj1": .., "obj2": .., "obj3": ..}
  # parse: json_file + output_file: "{trial_dir}/res.json"
  timeout: 300
  workdir: "."                # optional; relative to the YAML file. Default: the trial's own directory
  deterministic: true         # optional: same parameters always give the same result
```

**`deterministic: true`** (default `false`): set it if your tool always gives the same
result for the same parameter values. NSGA-II regularly proposes configurations it has
already evaluated, because a child can be an unchanged copy of a parent. With discrete
parameters this is common: in a 500-trial run on a space with two integer parameters
and one continuous one, 60 of 500 tool runs (12 %) repeated earlier configurations.
With `deterministic: true`, a repeated configuration reuses the stored result. The
sampler still sees it as a completed trial, but the tool doesn't run, the repeat doesn't
count towards `n_trials`, and it is left out of the analysis tables. `n_trials` then
means "distinct configurations evaluated". Results from imported, `run` and `refine`
trials are all reused. If parallel jobs get the same configuration, the tool runs once.
If the sampler proposes only already-evaluated configurations for a long stretch (it has
converged, or a fully discrete space is exhausted), the run stops with a warning before
reaching `n_trials`. Leave it `false` for stochastic tools (random seeds, subsampling):
there a repeat shows the run-to-run noise.

## The search space

```yaml
parameters:
  alpha:  {low: 0.0,  high: 1.0}                 # continuous
  lr:     {low: 1e-4, high: 1e-1, log: true}     # continuous, log-scaled
  thresh: {low: 0.0,  high: 1.0, step: 0.05}     # discrete grid 0.0, 0.05, ..., 1.0
  k:      {type: int, low: 5, high: 50}          # integers 5, 6, ..., 50
  window: {type: int, low: 10, high: 100, step: 10}
  depth:  {type: int, low: 1, high: 64, log: true}
```

Continuous, integer and stepped-float parameters can be mixed freely.
`high - low` must be a multiple of `step`, and `log` can't be combined with an
explicit `step`. Discrete parameters stay **ordered numeric** dimensions; they are
not treated as unordered categories. That matters because every sampler can then
use the ordering, i.e. that `k = 20` lies between 10 and 30. NSGA-II crosses over
and mutates them as numbers, TPE and GP model them on the number line, and CMA-ES
rounds its continuous proposals to the grid. When discrete parameters are present,
CMA-ES (`refine`, or `sampler: cmaes`) runs **with margin** (Hamano et al., 2022).
This keeps the sampling distribution from collapsing onto a single value of a
discrete parameter, which plain CMA-ES with rounding is prone to.

Values reach your tool exactly as written on the grid: integers as `20`, never
`20.0`, and stepped floats as `0.35`, never `0.35000000000000003`. `trials.csv`
and `recommendation.json` use the same clean values. `moptune import` skips rows
whose discrete parameters are off the grid, e.g. `k = 2.5`.

**Discrete parameters can mask the continuous ones.** On a coarse grid, the
objectives change in steps as a discrete parameter moves. A small error in a
weakly identified continuous parameter can then be traded against the choice of
grid point. So the continuous parameter is pinned down less precisely than in a
fully continuous problem, even when the discrete choice is exactly right. In that
case, look at the near-optimal parameter ranges in `recommendation.json` rather
than at the single best value.

A non-zero exit code, a timeout, a missing or non-finite objective all mark the trial
FAIL; the search continues. stdout/stderr/command of every trial are kept in
`output_dir/trials/<number>/`. Continuous parameter values are passed at full float precision.

## Method and design decisions

**Objectives are converted to shortfalls.** For each objective, dᵢ = distance from
the stated ideal in the bad direction (`value - ideal` when minimising,
`ideal - value` when maximising). Everything downstream minimises dᵢ ≥ 0, so
mixed directions need no special handling.

**Stage 1, `run`: map the whole front.** NSGA-II (default) is the right tool for
cheap evaluations, numeric (continuous or ordered discrete) parameters and budgets of hundreds to thousands: it
needs no surrogate model, parallelises trivially, and spreads its effort across the
whole front. That spread is what you want here, because you can't normalise the
objectives (next point) until you know the achievable range of each. NSGA-III is
the alternative for many (≥4) objectives. TPE, random, Sobol QMC and GP (needs
PyTorch; worthwhile only when evaluations become expensive) are also available.
`n_trials` is a total budget of completed trials, so `run` resumes. Storage is an
Optuna journal file, so you can start extra `moptune run` processes on the same
config to add workers.

**Normalisation (the decision that defines "equal importance").** Each shortfall
is rescaled to [0, 1] over the Pareto front: 0 = best value achieved on the front
(empirical ideal), 1 = worst value on the front (nadir). Equal weights then mean
"each objective's achievable trade-off range counts equally". Scaling by the
stated ideal would quietly down-weight any objective whose ideal is far out of
reach. Scaling by the range over all trials would let bad configurations set the
weights. The stated ideal is still reported (`shortfall_from_ideal`) to show how
far from perfect the recommendation is.

**Selection metric: augmented Chebyshev.** max ñᵢ + ρ Σ ñᵢ with ρ = 10⁻³. The max
term picks the most balanced configuration (the one whose worst objective is least
bad) and, unlike a weighted sum, can reach every point of a non-convex front. The
small sum term breaks ties, so the winner is properly Pareto-optimal rather than
only weakly so. L1 and L2 are reported for comparison. On a concave front (like
the DTLZ2 example) the L1 winner is a corner, not a compromise: that is a known
failure of weighted sums, not a bug.

**Choosing the selection metric: `search.selection_metric`.** augCheb is the default
and the recommended choice. `L1` (weighted sum Σ wᵢñᵢ) and `L2` (√Σ wᵢñᵢ²) can be
selected instead, in the config or per command with `--metric L1`:

```yaml
search:
  selection_metric: L1     # augCheb (default) | L1 | L2
```

The metric picks the recommended configuration and defines the near-optimal set
(`--tol` is in units of the chosen metric), the weight-robustness check, the
convergence curve (`best_<metric>`) and the plot colouring. `recommendation.json`
always reports the winners under all three metrics (`per_metric`) and records which
one was used (`selection_metric`). `refine` optimises the chosen metric, with one
refine study per metric and weighting (`<study>__refine_L1`, `..._w2-1_L1`). With
`strategy: compromise`, the metric is the search objective, so changing it on an
existing study is refused.

L1 is the right choice when you think in a fixed exchange rate between objectives: it
picks the front point where the front's slope equals the weight ratio. It only reaches
points on the convex hull of the front, though. On a concave or staircase-shaped front
it tends to jump to an end point, and a small weight change can flip it to the other
end. When the L1 (or L2) choice is an end point of the front, `analyze` says so. On the
arraylib example, equal weights give 70 matches / 52 multiple assignments with augCheb,
77 / 58 with L2 and 89 / 75 with L1. Under perturbed weights, L1 gives only 4 distinct
winners, against 17 for augCheb: its choice sits at a few points near the high-matches end.

**Weights: when one objective matters more.** Give an objective `weight: w`
(default 1). The selection metric becomes max wᵢñᵢ + ρ Σ wᵢñᵢ, with the weights
rescaled to mean 1, so only their ratio matters:

```yaml
objectives:
  num_matches:              {direction: maximize, ideal: 94.0, weight: 2}
  num_multiple_assignments: {direction: minimize, ideal: 0.0}
```

On a continuous front the weighted Chebyshev compromise is the point where wᵢñᵢ is
equal for all objectives. With weight 2 on matches, the recommendation therefore
gives up half as much of the matches range as of the multiple-assignments range.
For example, on a straight front from (80 matches, 0 MA) to (94, 30), equal weights
pick 87 / 15, weight 2 picks 89.3 / 20 and weight 4 picks 91.2 / 24. A weight is
relative to each objective's achievable range on the front, *not* to raw units.
"2" means "a given fraction of the matches range costs twice as much as the same
fraction of the MA range", not "one match is worth two multiple assignments".

Weights only affect the *choice* of configuration, not the front search (`run`).
That search maps the whole front either way, so you can re-run `analyze` with other
weights at no cost: `moptune analyze config.yaml --weight num_matches=2`. `refine`
optimises the weighted score, so each weighting gets its own refine study
(`<study>__refine_w2-1`, trials in `trials_refine_w2-1/`), and `refine --weight ...`
takes the same override. `analyze` uses the evaluations of every refine study
whatever weights steered them, because they are all valid data. The robustness check
perturbs the weights around *your* weights, and `recommendation.json` records the
weights used. With `strategy: compromise`, the weights enter the search objective
itself, so changing them on an existing study is refused.

**Stage 2, `refine`: exploit.** NSGA-II samples the compromise region only
sparsely. `refine` freezes the stage-1 normalisation and minimises the augmented
Chebyshev distance directly with WS-CMA-ES, which estimates the initial
mean/covariance from the best-scoring stage-1 trials. On the example, 150 refine
evaluations lowered the best score by about 9 % after stage 1 had plateaued, and
moved the distance parameter to 0.5015 (true optimum 0.5). Refine trials are a
separate Optuna study and are merged into the analysis.

**Robustness instead of a single winner.** With a continuous front, hundreds of
configurations are nearly tied, so "probability that this exact trial wins" is
uninformative. `analyze` reports:
- the **near-optimal set**: all front points within `--tol` (default 0.02, i.e. 2 %
  of each trade-off range) of the best score, and their parameter ranges, i.e. how
  precisely the data pin down the configuration;
- **sensitivity to the weights**: weights drawn from a Dirichlet distribution around
  equal, or around your `weight`s (c = 10 → SD ≈ 25 % per weight for 3 objectives; c = 1 → uniform over all
  weightings). It reports the 5–95 % range of the winning parameters. A wide range
  means the answer depends on how strictly you mean "equally important".

**Alternative search strategy: `strategy: compromise`.** This optimises the
augmented Chebyshev distance from the first trial, using fixed `scale` values that
you set per objective. Use it when you already know the trade-off scales and don't
need the front; otherwise prefer run → refine.

## Outputs (`output_dir/analysis/`)

| file | content |
|---|---|
| `recommendation.json` | recommended configuration, scores, near-optimal set, weight sensitivity, normalisation used |
| `trials.csv` | every complete trial: parameters, objectives, shortfalls `d_*`, normalised `n_*`, `pareto`, scores, `stage` |
| `pareto_front.csv`, `near_optimal.csv`, `weight_stability.csv`, `convergence.csv` | subsets / diagnostics |
| `objective_pairs.png` | 2-D projections of the objectives: front, compromise, ideal |
| `pareto_parallel.png` | normalised front, coloured by compromise score |
| `parameters_vs_score.png` | where the good compromises are in parameter space (profile-like view) |
| `convergence.png` | best score and hypervolume vs. trials; a plateau means more trials won't help |

Reading the results into R:

```r
library(tidyverse); library(jsonlite)
tr  <- read_csv("moptune_out/analysis/trials.csv")
rec <- fromJSON("moptune_out/analysis/recommendation.json")
ggplot(tr, aes(a, b, colour = augCheb)) + geom_point() + facet_wrap(~ cut(c, 4)) +
  scale_colour_viridis_c(direction = -1)
```

## Python API

```python
from moptune import load_config, run, refine, all_trials, analyse
cfg = load_config("config.yaml")
run(cfg); refine(cfg, n_trials=200)
res = analyse(cfg, all_trials(cfg), tol=0.02)
res.recommendation["best"]; res.front.head()
```

## Notes and limits

- Ideal values must really be best-possible. A warning is raised if any trial beats one.
- Imported trials (`moptune import`) are used by TPE/GP/random and in the analysis.
  NSGA-II/III only breed from their own generations.
- `n_trials` counts *completed* trials (with `deterministic: true`: completed trials that
  actually ran the tool), and moptune launches no more runs than needed:
  your tool runs `n_trials` + (number of failed runs) times, even with `n_jobs > n_trials`.
  Failed runs are replaced in a further round, which runs only as many jobs in parallel as
  trials are still missing. After 20 failures in a row (or `2 × n_jobs`, if larger) without a
  single success, `run`/`refine` stop with an error instead of retrying forever.
- With several `moptune run` processes on one study, each can finish the trials it has
  already started once the shared total is reached, so the total can exceed `n_trials` by
  up to (processes − 1) × `n_jobs`.
- Parameters are numeric: continuous, integer or stepped float. Unordered categorical
  choices (e.g. an algorithm name) are not supported yet.
- The result cache of `deterministic: true` is per process: with several `moptune run`
  processes on one study, a configuration that another process evaluated after this one
  started may be evaluated again.
- `sampler: qmc` needs scipy (`pip install scipy`); it is not a core dependency.
- Tests: `pytest` (72 tests, including end-to-end runs on DTLZ2 with continuous and mixed search spaces).

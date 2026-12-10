#!/usr/bin/env python3
"""Toy 'external tool' for the two-objective example: assigning mutants to plate wells.

Simulates an arrayed mutant library: 94 known mutants, each truly located in one of
384 wells. A mutant's reads land in its true well and in up to six wrong wells (cross-talk
from pooling / index hopping); a wrong well can even out-read the true one. Sequencing
depth is very uneven.
There are also 20 contaminant barcodes that are not library members, with their reads
spread over 2-4 wells, and a few stray background reads everywhere.

The read table is simulated once with a fixed seed, so the tool is deterministic:
the same settings always give the same result (hence `deterministic: true`).

Three hyperparameters decide in which wells a barcode is called:
  --global_thr  (int)    a well needs at least this many reads of the barcode
  --local_thr   (float)  ... and at least this fraction of the barcode's best well
  --max_wells   (int)    barcodes called in more wells than this are dropped as unresolvable

Two objectives, printed as JSON on the last stdout line:
  num_matches               library mutants called in their true well  (maximise, ideal 94)
  num_multiple_assignments  barcodes called in more than one well      (minimise, ideal 0)

Each hyperparameter trades the two objectives differently: global_thr removes weak
wells (and shallow mutants with them), local_thr removes wells that are weak relative
to the barcode's best well, and max_wells gives up on ambiguous barcodes entirely.
"""
import argparse
import json

import numpy as np

N_MUTANTS, N_WELLS, N_CONTAMINANTS = 94, 384, 20


def simulate_reads(seed: int = 0):
    """Return reads[barcode, well] (library mutants first, then contaminants) and true wells."""
    rng = np.random.default_rng(seed)
    depth = rng.lognormal(mean=np.log(200), sigma=1.2, size=N_MUTANTS)
    true_well = rng.choice(N_WELLS, size=N_MUTANTS, replace=False)
    reads = np.zeros((N_MUTANTS + N_CONTAMINANTS, N_WELLS))
    for m in range(N_MUTANTS):
        reads[m, true_well[m]] = rng.poisson(depth[m])
        n_wrong = rng.integers(1, 7)
        wrong = rng.choice(np.setdiff1d(np.arange(N_WELLS), true_well[m]), n_wrong, replace=False)
        # cross-talk is usually weaker than the true well, but can exceed it (early contamination)
        reads[m, wrong] += rng.poisson(depth[m] * 2.0 * rng.beta(1.5, 3.0, size=n_wrong))
    for j in range(N_MUTANTS, N_MUTANTS + N_CONTAMINANTS):
        total, n = rng.lognormal(np.log(60), 0.4), rng.integers(2, 5)
        wells = rng.choice(N_WELLS, n, replace=False)
        reads[j, wells] = rng.poisson(total * rng.dirichlet(np.full(n, 4.0)))
    for r in range(len(reads)):
        wells = rng.choice(N_WELLS, rng.poisson(10), replace=False)
        reads[r, wells] += rng.integers(1, 4, size=len(wells))
    return reads, true_well


def evaluate(reads, true_well, global_thr: int, local_thr: float, max_wells: int):
    called = (reads >= global_thr) & (reads >= local_thr * reads.max(axis=1, keepdims=True))
    called &= (called.sum(axis=1) <= max_wells)[:, None]
    num_matches = int(called[np.arange(N_MUTANTS), true_well].sum())
    num_multiple = int((called.sum(axis=1) > 1).sum())
    return {"num_matches": num_matches, "num_multiple_assignments": num_multiple}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--global_thr", type=int, required=True)
    ap.add_argument("--local_thr", type=float, required=True)
    ap.add_argument("--max_wells", type=int, required=True)
    a = ap.parse_args()
    reads, true_well = simulate_reads()
    result = evaluate(reads, true_well, a.global_thr, a.local_thr, a.max_wells)
    print(f"global_thr={a.global_thr} local_thr={a.local_thr} max_wells={a.max_wells}")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

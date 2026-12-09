#!/usr/bin/env python3
"""Toy 'external tool' for testing moptune: the DTLZ2 benchmark with 3 objectives.

Parameters a, b, c in [0, 1]. a and b move along the front, c controls distance
to it (c = 0.5 is optimal). The true Pareto front is the positive octant of the
unit sphere in (f1, f2, f3). To mimic mixed directions, f2 is reported as
'quality' = 1 - f2 (to be maximised, ideal 1).

With ideal-nadir normalisation and equal weights, the Chebyshev compromise is
f1 = f2 = f3 = 1/sqrt(3) ~= 0.577, i.e. quality ~= 0.423.

Prints log lines followed by a JSON object on the last line.
"""
import argparse
import json
import math
import random
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--a", type=float, required=True)
ap.add_argument("--b", type=float, required=True)
ap.add_argument("--c", type=float, required=True)
ap.add_argument("--fail-prob", type=float, default=0.0)
args = ap.parse_args()

if random.random() < args.fail_prob:
    print("simulated crash", file=sys.stderr)
    sys.exit(3)

g = (args.c - 0.5) ** 2
h = math.pi / 2
f1 = (1 + g) * math.cos(args.a * h) * math.cos(args.b * h)
f2 = (1 + g) * math.cos(args.a * h) * math.sin(args.b * h)
f3 = (1 + g) * math.sin(args.a * h)

print(f"evaluating a={args.a:.4f} b={args.b:.4f} c={args.c:.4f}")
print(json.dumps({"f1": f1, "quality": 1 - f2, "f3": f3}))

#!/usr/bin/env python3
"""DTLZ2 on a mixed search space, for tests.

--k : integer 0..20      -> a = k / 20         (discrete, moves along the front)
--b : float on a 0.05 grid in [0, 1]           (discrete, moves along the front)
--c : continuous in [0, 1]                     (distance to the front; c = 0.5 optimal)

Exits non-zero if k is not written as an integer or b is not an exact 0.05-grid
literal, so tests fail if moptune passes values like '4.0' or '0.30000000000000004'.
"""
import argparse
import json
import math
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--k", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--c", type=float, required=True)
args = ap.parse_args()

if not re.fullmatch(r"-?\d+", args.k):
    sys.exit(f"k must be an integer literal, got {args.k!r}")
if not re.fullmatch(r"\d+(\.\d{1,2})?", args.b) or abs(float(args.b) * 20 - round(float(args.b) * 20)) > 1e-12:
    sys.exit(f"b must be an exact 0.05-grid literal, got {args.b!r}")

a, b, c = int(args.k) / 20, float(args.b), args.c
g = (c - 0.5) ** 2
h = math.pi / 2
f1 = (1 + g) * math.cos(a * h) * math.cos(b * h)
f2 = (1 + g) * math.cos(a * h) * math.sin(b * h)
f3 = (1 + g) * math.sin(a * h)
print(json.dumps({"f1": f1, "quality": 1 - f2, "f3": f3}))

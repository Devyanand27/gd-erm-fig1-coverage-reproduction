#!/usr/bin/env python3
"""Compare an independent full rerun (all 6 settings x 1000 reps x 50 iterations) with the published results.

Both runs use the same code path (run_rep) and the same per-repetition seeds [20261203, setting, rep],
so they should agree to floating-point round-off. The worker count may differ: the rerun used --jobs 2,
the original used --jobs 8. Seeds are per repetition, so the chunking does not change the numbers.
Reports, per setting and array: exact equality, max abs difference, and for coverage the number of
differing (rep, t) cells. Then recomputes the reported statistics (median/IQR at t = 10..50) from the
rerun alone.
Usage: python compare_full_rerun.py --published results/results.npz --rerun runs/full_rerun_2026-12-06/results.npz
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--published", default="results/results.npz")
ap.add_argument("--rerun", required=True)
a = ap.parse_args()
P, R = np.load(a.published), np.load(a.rerun)
assert sorted(P.files) == sorted(R.files), "different keys"
ok = True
for k in sorted(P.files):
    p, r = P[k], R[k]
    eq = np.array_equal(p, r)
    d = float(np.max(np.abs(p - r))) if p.shape == r.shape else float("nan")
    extra = f" differing cells={int((p != r).sum())}" if k.endswith("/cov") else ""
    print(f"{k:<24} shape={r.shape} identical={eq} max|diff|={d:.2e}{extra}")
    ok &= p.shape == r.shape and (eq or d < 1e-9)
print("\nRerun statistics (computed from the rerun file only):")
print(f"{'setting':<14} " + " ".join(f"t={t}: med [q25,q75]".ljust(26) for t in range(10, 51, 10)))
for s in sorted({k.split('/')[0] for k in R.files}):
    c = R[f"{s}/cov"]
    cells = []
    for t in range(10, 51, 10):
        q1, m, q3 = np.percentile(c[:, t - 1], [25, 50, 75])
        cells.append(f"{m:.3f} [{q1:.3f},{q3:.3f}]".ljust(26))
    print(f"{s:<14} " + " ".join(cells))
print("\nFULL RERUN MATCHES PUBLISHED RESULTS" if ok else "\nMISMATCH")
raise SystemExit(0 if ok else 1)

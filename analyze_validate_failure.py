#!/usr/bin/env python3
"""Explain the `validate --reps 3` failures using the stored B = 1000 repetitions (no simulation).

`validate` applies these per-repetition thresholds (copied from gd_inference_repro.py):
  V1 (squared)   |sigma2_hat(1) / (7/phi) - 1| < 0.15
  V2 (p-Huber)   |sigma2_hat(1) / 8.930 - 1| < 0.08          (8.930 = 2-D MC reference printed by validate)
  V4 (all)       |emp_mse/sigma2_hat - 1| < 0.10  and  |mean_bias| < 0.5*sqrt(emp_mse/n) + 0.05   at t = 10, 30, 50
For each setting this script reports, over the 1000 stored reps:
  - the per-rep failure rate of each threshold (how often a single rep fails by chance),
  - the probability that one rep fails at least one threshold. `validate --reps N` runs N reps per setting
    but evaluates the thresholds only on the LAST rep (variable `r` after the loop), so this is the per-setting
    FAIL probability whatever N is; the last line gives P(all 6 settings pass) = prod(1 - p),
  - whether the quantities are biased on average (mean +/- standard error over reps), which is what
    would indicate a genuine method/implementation problem.
Usage: python analyze_validate_failure.py [--results results]
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); a = ap.parse_args()
z = np.load(os.path.join(a.results, "results.npz"))
n, phi = 1000, 1.2
S = ["squared-gauss", "squared-t10", "squared-bern", "phuber-gauss", "phuber-t10", "phuber-bern"]
print("setting        | per-rep fail rate: sig2(1)  V4 ratio(t10/30/50)   V4 bias(t10/30/50) | P(>=1 FAIL, one rep) |"
      " mean emp/sig2 t50 +/- SE | mean bias t50 +/- SE")
allpass = []
for s in S:
    sig2, emp, bias = z[f"{s}/sig2"], z[f"{s}/emp_mse"], z[f"{s}/mean_bias"]
    if s.startswith("squared"):
        f1 = np.abs(sig2[:, 0] / (7 / phi) - 1) >= 0.15
    else:
        f1 = np.abs(sig2[:, 0] / 8.930 - 1) >= 0.08
    fr, fb = [], []
    anyfail = f1.copy()
    for t in (10, 30, 50):
        r = emp[:, t - 1] / sig2[:, t - 1]
        b = np.abs(bias[:, t - 1]) >= 0.5 * np.sqrt(emp[:, t - 1] / n) + 0.05
        fr.append((np.abs(r - 1) >= 0.10).mean()); fb.append(b.mean())
        anyfail |= (np.abs(r - 1) >= 0.10) | b
    p1 = anyfail.mean()
    allpass.append(1 - p1)
    r50 = emp[:, -1] / sig2[:, -1]; b50 = bias[:, -1]
    print(f"{s:<14} | {f1.mean():.3f}  {'/'.join(f'{x:.2f}' for x in fr)}  {'/'.join(f'{x:.2f}' for x in fb)} | "
          f"{p1:.3f}                | {r50.mean():.4f} +/- {r50.std(ddof=1)/np.sqrt(len(r50)):.4f} | "
          f"{b50.mean():+.4f} +/- {b50.std(ddof=1)/np.sqrt(len(b50)):.4f} (per-rep sd {b50.std(ddof=1):.3f})")
print(f"P(validate reports ALL PASS) = prod over settings = {np.prod(allpass):.4f}")

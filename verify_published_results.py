#!/usr/bin/env python3
"""Audit the published results without rerunning the Monte-Carlo study.

Checks (all read the files in results/ and need only numpy):
  C1  results.npz equals the concatenation of the per-worker (48 for --jobs 8) task_<setting>_<chunk>.npz files.
  C2  summary.json (medians/quartiles/min/max at t = 10..50) equals values recomputed from results.npz.
  C3  B = 1000 reps x 50 iterations for each of the 6 settings.
  C4  Coverage claim: median per-rep coverage at t = 10,20,30,40,50 lies in [0.93, 0.97]
      (the band fixed in the original analysis), also reported for every t = 1..50.
  C5  Variance calibration over all 1000 reps: mean_b (emp_MSE_b / sigma2_hat_b) in [0.95, 1.05]
      at t = 10, 30, 50; QQ sample (coordinate 1, t = 50) has SD in [0.9, 1.1].
  C6  Exact-seed reruns: recompute --reruns randomly chosen repetitions with gd_inference_repro.run_rep
      and compare with the stored arrays (coverage bit-for-bit, sigma2 to rtol 1e-12).
      Each rerun takes ~1-4 s on one CPU core. Use --reruns 0 to skip.

Usage: python verify_published_results.py [--results results] [--reruns 12] [--seed 0]
Exit code 0 iff every check passes.
"""
import argparse
import json
import os
import sys

import numpy as np

SETTINGS = ["squared-gauss", "squared-t10", "squared-bern",
            "phuber-gauss", "phuber-t10", "phuber-bern"]  # order = SETTINGS in gd_inference_repro.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--reruns", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    z = np.load(os.path.join(a.results, "results.npz"))
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")

    # C1
    keys = ["cov", "sig2", "emp_mse", "mean_bias", "Ehat", "qq"]
    same = True
    for si, s in enumerate(SETTINGS):
        nw = len([f for f in os.listdir(a.results) if f.startswith(f"task_{si}_") and f.endswith(".npz")])
        parts = [np.load(os.path.join(a.results, f"task_{si}_{w}.npz")) for w in range(nw)]
        for k in keys:
            same &= np.array_equal(np.concatenate([p[k] for p in parts]), z[f"{s}/{k}"])
    check("C1 results.npz == concat(task_*.npz)", same)

    # C2
    summ = json.load(open(os.path.join(a.results, "summary.json")))
    diff = 0.0
    for r in summ["rows"]:
        c = z[f"{r['setting']}/cov"][:, r["t"] - 1]
        q25, q75 = np.percentile(c, [25, 75])
        diff = max(diff, abs(np.median(c) - r["median"]), abs(q25 - r["q25"]), abs(q75 - r["q75"]),
                   abs(c.min() - r["min"]), abs(c.max() - r["max"]))
    check("C2 summary.json reproduces from results.npz", diff < 1e-12, f"(max abs diff {diff:.1e}, {len(summ['rows'])} rows)")

    # C3
    shapes = {s: z[f"{s}/cov"].shape for s in SETTINGS}
    check("C3 shapes (B, T) = (1000, 50)", all(v == (1000, 50) for v in shapes.values()))

    # C4 / C5
    print("\nsetting        | median cov t=10..50 (step 10)   | median range t=1..50 | mean cov | "
          "mean emp/sig2 t=10,30,50 | QQ sd")
    for s in SETTINGS:
        cov = z[f"{s}/cov"]
        med = np.median(cov, axis=0)
        ratio = z[f"{s}/emp_mse"] / z[f"{s}/sig2"]
        r = [ratio[:, t - 1].mean() for t in (10, 30, 50)]
        qsd = z[f"{s}/qq"].std()
        print(f"{s:<14} | {' '.join(f'{med[t-1]:.3f}' for t in range(10, 51, 10))} | "
              f"[{med.min():.3f}, {med.max():.3f}]       | {cov.mean():.4f}   | "
              f"{' '.join(f'{x:.3f}' for x in r)}          | {qsd:.3f}")
        check(f"C4 {s}: medians at t=10..50 in [0.93,0.97]",
              all(0.93 <= med[t - 1] <= 0.97 for t in range(10, 51, 10)))
        check(f"C5 {s}: mean emp/sig2 in [0.95,1.05] and QQ sd in [0.9,1.1]",
              all(0.95 <= x <= 1.05 for x in r) and 0.9 <= qsd <= 1.1)

    # C6
    if a.reruns > 0:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import gd_inference_repro as g
        rng = np.random.default_rng(a.seed)
        n_ok = 0
        for i in range(a.reruns):
            si = i % len(SETTINGS)
            b = int(rng.integers(0, 1000))
            r = g.run_rep(g.SETTINGS[si], np.random.default_rng([g.BASE_SEED, si, b]))
            s = g.SETTINGS[si].name
            good = np.array_equal(r["cov"], z[f"{s}/cov"][b]) and np.allclose(r["sig2"], z[f"{s}/sig2"][b], rtol=1e-12)
            n_ok += good
            print(f"    rerun {s} rep {b}: {'match' if good else 'MISMATCH'}")
        check("C6 exact-seed reruns match stored arrays", n_ok == a.reruns, f"({n_ok}/{a.reruns})")

    print("\nALL CHECKS PASS" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

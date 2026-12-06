# Audit log - 2026-12-06 (UTC)

Scope: verify the published outputs and documentation for arXiv:2412.09498v3 Fig. 1 (middle) and (second pass, same day) rerun the full study independently.
Environment: Python 3.12.3, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, 2 CPU cores.
Starting point: HF dataset Devya27/gd-erm-fig1-repro at commit a657cd8c4add7ce7c10c6e74661d1e69d1e3d957.

| Check | Method | Outcome |
|---|---|---|
| Raw files consistent | concat(task_<s>_<w>.npz) vs results.npz, all 6 arrays | identical |
| summary.json correct | recomputed median/q25/q75/min/max at t=10..50 | max abs diff 0 |
| Data size | shapes per setting | (1000, 50) each |
| Results produced by the code | reran reps 0 and 999 of every setting, then 48 random and 12 random reps (72 total) with seed [20261203, s, b] | 72/72 coverage bit-identical; sigma2 rel. err <= 1.1e-15 |
| Code vs paper | read Algorithm 1 (p.19), (3.1), (3.2), (4.4), Sec. 6.1-6.2 (pp. 27-28) | matches; interpretations: Rademacher for Bernoulli, variance-5 for N(0,5) |
| Variance calibration | mean_b emp_MSE/sigma2 over 1000 reps, t=10,30,50 | 0.996-1.008 |
| Built-in validate | `gd_inference_repro.py validate --reps 3` | 11 FAIL lines, exit 1 (single-rep thresholds; see validate_reps3_output.txt) |
| Full independent rerun | `gd_inference_repro.py full --B 1000 --jobs 2`, OMP_NUM_THREADS=1, 2 vCPU, 14:47:40-16:19:01 UTC | exit 0; coverage identical in all 300,000 cells; other arrays <= 1.2e-14; summary rows identical (`runs/full_rerun_2026-12-06/`) |
| validate failure analysis | per-rep threshold failure rates from 1000 stored reps | P(single rep fails) 0.49-0.77; P(all pass) 0.0019; aggregate bias none (`validate_failure_analysis.txt`) |
| Paper figure | rendered p. 28 and compared by eye | paper: boxes at t=10..50 centred near 0.95, whiskers within ~0.90-0.98; repro matches |

Original `gd_inference_repro.py` sha256 (as run): bca325f0eac34ddc6a6eaa1d3d94389765d2f39adcc6593ae811147531f8dcb8.
Edited copy differs only in docstring text and one check label (sha256 94a622121b15d57f6329aecaad54cd1336d4e785ed14ba89900e5674b9338e34).
results/results.npz sha256: a343456a645a27d3b01ad02a0ea3aa4e22388566e91ee499d0bf8e5e72419345.

Not verified: HF Job log 6b112c87219d723235d63870 (403: token lacks job.read), wall time and cost (about $0.05),
and the private ML Intern conversation 6b111a8ef8f71b9c9de6a22d.

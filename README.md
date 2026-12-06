---
pretty_name: "GD-ERM Fig. 1 (middle) coverage reproduction - arXiv:2412.09498v3"
tags:
- reproducibility
- statistics
- arxiv:2412.09498
---

# Reproduction: debiased gradient-descent CI coverage (Fig. 1, middle column) - arXiv:2412.09498v3

Reproduction of one claim from *Gradient Descent Inference in Empirical Risk Minimization*
(Qiyang Han and Xiaocong Xu), [arXiv:2412.09498v3](https://arxiv.org/abs/2412.09498v3).
The method was implemented from the paper's text; no official code was found.

- GitHub: https://github.com/Devyanand27/gd-erm-fig1-coverage-reproduction
- Hugging Face: https://huggingface.co/datasets/Devya27/gd-erm-fig1-repro

## Claim under test

Section 6.1-6.2 and Figure 1 (middle column), p. 28: for linear regression with
m = 1200, n = 1000, signal mu*_i i.i.d. |N(0,5)|, initialization mu^(0) ~ N(0, I_n), step size eta = 0.3,
50 gradient-descent iterations and B = 1000 Monte-Carlo repetitions, the debiased-GD 95% confidence
intervals (Eq. 4.4, variance from Eq. 3.2) "achieve approximate nominal coverage" for all coordinates,
for three designs (sqrt(n)A with N(0,1), t(10), Bernoulli(1/2) entries normalised to variance 1), under

- squared loss with N(0,1) noise (Fig. 1 top row), and
- pseudo-Huber loss (delta = 1) with t(2) noise (Fig. 1 bottom row).

The paper shows box plots of per-repetition coverage at t = 10, 20, 30, 40, 50 and gives no numbers,
so the comparison is against "approximately 95%". The pass rule fixed by the original analysis was:
median per-repetition coverage in [0.93, 0.97] at each plotted iteration; below 0.92 = clear failure.

## Verdict: **reproduced (claim supported)**

Median per-repetition coverage (each repetition covers n = 1000 coordinates), B = 1000:

| setting | t=10 | t=20 | t=30 | t=40 | t=50 |
|---|---|---|---|---|---|
| squared, Gaussian | 0.949 | 0.949 | 0.950 | 0.950 | 0.949 |
| squared, t(10) | 0.950 | 0.950 | 0.950 | 0.950 | 0.950 |
| squared, Bernoulli (Rademacher) | 0.951 | 0.951 | 0.951 | 0.951 | 0.950 |
| pseudo-Huber, Gaussian | 0.950 | 0.950 | 0.950 | 0.950 | 0.950 |
| pseudo-Huber, t(10) | 0.950 | 0.950 | 0.950 | 0.950 | 0.950 |
| pseudo-Huber, Bernoulli (Rademacher) | 0.950 | 0.950 | 0.950 | 0.951 | 0.950 |

- All 30 medians lie in [0.949, 0.951]. Over all 50 iterations, the medians also lie in [0.949, 0.951].
- Interquartile ranges are about [0.941, 0.958]. Per-repetition minima are 0.898-0.920 and maxima 0.972-0.981.
  By eye, this matches the tight boxes centred on 0.95 in the paper's Figure 1 (middle).
- Calibration of the variance estimate (uses the known mu*): the mean over 1000 reps of
  (empirical MSE of the debiased iterate) / sigma_hat^2 is 0.996-1.008 at t = 10, 30, 50 in every setting.
- QQ sample (coordinate 1, t = 50, 1000 reps): correlation with N(0,1) quantiles is 0.998-0.9996, and the SD is 0.986-1.041.

![Fig. 1 middle layout](results/fig1_middle_style.png)

## What was independently checked vs. only reported

This is an independent reproduction: the code was written from the paper, not taken from the authors.
Step-by-step status: `CHECKLIST.md`.

**Full independent rerun (2026-12-06).** The complete study (6 settings x 1000 reps x 50 iterations) was rerun
from scratch with the published code (sha256 `94a62212...`, identical `run_rep` to the ML Intern run) on a
2-vCPU Lor sandbox with `OMP_NUM_THREADS=1`, `--jobs 2`. Wall time was 5480 s and the run exited 0.
Everything is in `runs/full_rerun_2026-12-06/`: log, environment, raw `task_*.npz`, `results.npz`, `summary.json`, plots,
and comparison output.

- Coverage is **identical in all 6 x 1000 x 50 cells** to the published `results/results.npz`. sigma_hat^2, MSE,
  bias, E_hat and the QQ samples differ by at most 1.2e-14 (absolute) (floating-point round-off from the different BLAS threading).
- The rerun's `summary.json` rows (medians, quartiles, min, max at t = 10..50) are identical to the published ones.
- `verify_published_results.py` checks C1-C5 also pass on the rerun directory.

Because both runs use the same code and seeds, the rerun confirms that the published numbers are exactly what this
implementation produces. It does not test the implementation against a second, independent one.

Other independent checks (output in `evidence/`):

1. `results/results.npz` is exactly the concatenation of the 48 per-worker `task_*.npz` files.
2. Every number in `results/summary.json` and in the table above recomputes exactly from `results.npz`.
3. Before the full rerun, 72 single repetitions were recomputed from their seeds `[20261203, setting, rep]` and matched.
4. The code was compared line by line with Algorithm 1 (p. 19), Eqs. (3.1), (3.2) and (4.4), and the
   Section 6.1-6.2 settings. It matches, given the interpretations listed under Deviations.
5. With squared loss, tau_hat equals the closed-form population recursion (max relative error 0.0000)
   and tau_hat[1,1] = -phi*eta = -0.36. Over 1000 reps, the mean of sigma_hat^2(1) is 5.83-5.84;
   the closed form is 7/phi = 5.833.

Only reported (from the original ML Intern run; not checkable with the available access):

- Wall time 8m23s on 8 vCPU, compute cost (about $0.05) and a cancelled first job (6b112715219d723235d62e52;
  successful run 6b112c87219d723235d63870). The job pages require the owner's login, and the available token lacks `job.read`.
- The ML Intern conversation (public share link: https://huggingface.co/chat/r/a7W_0gW?leafId=8aad52c2-6e25-49c9-ad7d-7c33fef0cfc8)
  was cross-checked against the repository in `evidence/ML_INTERN_PROVENANCE.md`. Commit ids, numpy version, the
  validation history and all result numbers agree.

## Why `validate --reps 3` fails (investigated, not relabelled)

`python gd_inference_repro.py validate --reps 3` exits 1 with 11 FAIL lines (`evidence/validate_reps3_output.txt`).
This is the expected behaviour of a **small-sample check with thresholds that are too tight**, not a defect of the method:

- `validate` runs N reps per setting but evaluates its thresholds only on the **last** rep.
  The thresholds are: |emp_MSE/sigma_hat^2 - 1| < 0.10, |mean bias| < 0.5 sqrt(MSE/n) + 0.05, and sigma_hat^2(1) within 8%
  (pseudo-Huber) or 15% (squared) of a reference value.
- In the 1000 stored reps, a single rep fails at least one of these thresholds with probability 0.49-0.51
  (squared loss) and 0.73-0.77 (pseudo-Huber). The chance that all 6 settings pass is 0.0019
  (`analyze_validate_failure.py`, output in `evidence/validate_failure_analysis.txt`; the same numbers come out of the rerun).
- A genuine bias would appear in the averages, and it does not. The mean bias at t=50 is within 1 SE of 0 in every setting.
  The mean emp_MSE/sigma_hat^2 at t=50 is 0.998-1.008. Squared-Gaussian (1.0077 +/- 0.0030) and squared-t(10) (1.0063 +/- 0.0031)
  sit about 2 SE above 1: a possible variance underestimate below 1%, which corresponds to a coverage loss of roughly 0.1 percentage point.
  This is consistent with the observed medians of 0.949-0.950.
- The ML Intern conversation shows the same pattern. Single squared-loss reps showed ratios around 1.2, which it then traced to
  per-rep noise with a 100-rep average.

The `validate` code is left unchanged so it still records what was run. Use `verify_published_results.py` for aggregate checks.

## Problems found and fixed in the audit

| Issue | Fix |
|---|---|
| The README said `validate --reps 3` passes "all checks". It exits 1 with 11 FAIL lines. | Investigated (section above) and documented; it is not relabelled as a pass. |
| The script docstring gave the V1 targets as -0.25 and 8.4 (computed with phi = 5/6). The code checks the correct values, -0.36 and 5.833. | Corrected the docstring and the check label. `run_rep` and all numerics are unchanged. |
| The README quoted single-run numbers that could not be verified ("measured 5.91", "mean over 120 reps 0.977-1.01"). | Replaced with values recomputed from the 1000 stored reps. |
| The original box plots draw all 50 iterations, with unreadable x labels and no legend. | Kept them and added `results/fig1_middle_style.png` in the paper's layout (t = 10-50, with a legend), redrawn from the stored data by `plot_fig1_middle.py`. |
| The README gave the venue as "NeurIPS 2026". Neither arXiv v3 nor the PDF states a venue. | Removed. |

## Implementation (`gd_inference_repro.py`)

- GD recursion (2.1) with no regulariser (identity prox), eta = 0.3.
- Algorithm 1: L_hat_k = diag{-eta_{s-1} d11L_{s-1}((A mu^(s-1))_k, Y_k)};
  tau_hat_k = phi (I - L_hat_k O_t(rho_hat))^{-1} L_hat_k; tau_hat = mean_k tau_hat_k;
  rho_hat = I + (tau_hat + I) O_t(rho_hat^(t-1)) (P' = 1 because there is no regulariser).
- Debiased iterate (3.1) with omega_hat = tau_hat^{-1}. Variance (3.2):
  sigma_hat^2 = omega_hat_{t,.} Sigma_hat_W omega_hat_{t,.}^T, with
  Sigma_hat_W = {phi eta^2 <d1L_{r-1}, d1L_{s-1}>/m}. CI (4.4): mu_hat_db +/- 1.959964 sigma_hat.
  In the linear model b_db = 1, so no bias estimate is needed (Section 4).
- The coverage of one repetition is the fraction of its n = 1000 coordinates whose CI contains mu*_l.

## Deviations and assumptions

1. **The Bernoulli(1/2) design is read as Rademacher (+/-1).** "Proper normalization ... so that the variance
   is 1" is read as centring and scaling, because (A2) requires mean-0 entries. An uncentred {0, 2}-type
   reading was not run.
2. **|N(0,5)| is read as variance 5** (mu*_i = sqrt(5)|g|), following the usual N(mean, variance) notation.
3. The t(2) noise is used unscaled; the paper normalises only the designs.
4. The paper gives no seeds. This study uses base seed 20261203; repetition b of setting s uses `[20261203, s, b]`.
5. The comparison with the paper is qualitative, because Figure 1 shows box plots without numbers.

## Limitations

- There is one implementation, written by the same agent that ran it. It was not compared with a second independent implementation;
  the full rerun checks reproducibility, not correctness.
- The interpretations (Rademacher for Bernoulli, variance 5 for |N(0,5)|) were not tested with alternative readings.
- Only the middle column of Figure 1 is in scope. The left panel (generalisation error, CI length) and the right panel
  (QQ) were not compared formally; a QQ summary is included for context.
- Only the paper's settings were run: one value each for eta, m/n and the signal prior.
- No license has been chosen for this repository yet.

## Files

| Path | Content |
|---|---|
| `gd_inference_repro.py` | Simulation (`full`), built-in sanity checks (`validate`), tables and plots (`analyze`) |
| `verify_published_results.py` | Audit checks C1-C6 on a results directory, including exact-seed reruns |
| `compare_full_rerun.py` | Compares a full rerun with the published results |
| `analyze_validate_failure.py` | Per-rep failure rates of the `validate` thresholds, from the stored data |
| `runs/full_rerun_2026-12-06/` | Independent full rerun: `run_command.sh`, `full_run.log`, `env.txt`, `code_sha256.txt`, raw `task_*.npz`, `results.npz`, `summary.json`, plots, comparison and verification output |
| `CHECKLIST.md` | Paper steps, each marked completed / incomplete / not verifiable |
| `plot_fig1_middle.py` | Redraws the paper-layout figure from `results/results.npz` |
| `results/results.npz` | All 6 settings: per-rep coverage, sigma_hat^2, empirical MSE, mean bias and E_hat (each 1000 x 50), plus QQ samples |
| `results/task_<s>_<w>.npz` | Raw per-worker outputs (setting s = 0..5, worker w = 0..7) |
| `results/summary.json` | Median, quartiles, min and max at t = 10..50, and QQ correlations |
| `results/coverage_box_{squared,phuber}.png`, `results/qq_t50.png` | Original plots |
| `results/fig1_middle_style.png` | Paper-layout coverage figure (added in the audit) |
| `evidence/` | Audit outputs: `AUDIT.md`, `ML_INTERN_PROVENANCE.md`, `verify_published_results_output.txt`, `validate_reps3_output.txt`, `validate_failure_analysis.txt` |
| `REPORT.md`, `RESULTS_SUMMARY.md` | Short report and one-page summary (updated in the audit) |
| `FILES_AND_EVIDENCE.md` | File index with the verification status of each file |
| `SUBMISSION.md` | Text for the submission form |

## Reproduce

```bash
pip install numpy scipy matplotlib
python verify_published_results.py --reruns 12       # audits the stored results in about 1 min; no simulation
OMP_NUM_THREADS=1 python gd_inference_repro.py full --B 1000 --jobs 8 --outdir results   # full study; ~8 min on 8 vCPU (reported), 91 min on 2 vCPU (audit)
bash runs/full_rerun_2026-12-06/run_command.sh runs/my_rerun   # exact audit rerun + comparison with the published results
python gd_inference_repro.py analyze --results results/results.npz --outdir analysis
python plot_fig1_middle.py --results results
```

The original run was slowed down 30x when 8 workers used unpinned BLAS threads, so pin threads with `OMP_NUM_THREADS=1`.

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a></div>

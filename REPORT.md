# Reproduction Report: Debiased Gradient-Descent CI Coverage

Paper: *Gradient Descent Inference in Empirical Risk Minimization* (Q. Han and X. Xu), arXiv:2412.09498v3.
Target: Figure 1, middle column (p. 28), with settings from Sections 6.1-6.2.

## Claim

For linear regression without regularisation, the debiased gradient-descent 95% confidence intervals
(Eq. 4.4, with variance estimate Eq. 3.2) achieve approximately nominal coordinatewise coverage. This should hold for all
three designs (Gaussian, t(10), Bernoulli(1/2)) under both squared loss with N(0,1) noise and pseudo-Huber
loss (delta = 1) with t(2) noise. The paper plots the coverage at iterations 10, 20, 30, 40 and 50.

## Setup (from the paper; implemented in `gd_inference_repro.py`)

- m = 1200, n = 1000, mu*_i i.i.d. |N(0,5)| (read as variance 5), mu^(0) ~ N(0, I_n).
- eta = 0.3, 50 GD iterations, B = 1000 Monte-Carlo repetitions per setting, 6 settings.
- The design sqrt(n)A has i.i.d. N(0,1), t(10)/sqrt(1.25), or Rademacher (+/-1) entries, so each entry of A has variance 1/n.
- Algorithm 1 (p. 19) gives tau_hat and rho_hat; the debiased iterate follows (3.1), the variance (3.2) and the CI (4.4) with z = 1.959964.
- No official code exists, so the method was implemented from the paper.

## Results (recomputed from `results/results.npz` during the audit)

The median of per-repetition coverage (fraction of the 1000 coordinates covered) is between 0.949 and 0.951
in all 30 (setting, iteration) cells, and also at every iteration from 1 to 50. The 25th percentiles are 0.941-0.945
and the 75th percentiles 0.955-0.958. Per-repetition minima are 0.898-0.920. The mean of (empirical MSE / sigma_hat^2) over
the 1000 reps is 0.996-1.008. The QQ correlation at t = 50 is 0.9981-0.9996. See the table in `README.md`.

## Verdict: reproduced (claim supported)

All medians fall inside the pre-set band [0.93, 0.97] and none falls below 0.92. The box-plot spread is consistent with
Figure 1 (middle). Because the paper gives only plots, the comparison is qualitative.

## Verification status

- **Independently checked:** file integrity (task files == results.npz), `summary.json` == recomputation,
  72 exact-seed repetition reruns (all bit-identical), the code against Algorithm 1 and Eqs. (3.1), (3.2) and (4.4),
  and closed-form checks for squared loss. Script: `verify_published_results.py`; output: `evidence/`.
- **Full independent rerun (2026-12-06):** all 6 x 1000 reps x 50 iterations were rerun from scratch (2 vCPU, 5480 s, exit 0).
  Coverage is identical in every cell; other arrays differ by <= 1.2e-14. Evidence: `runs/full_rerun_2026-12-06/`.
- **Not inspected:** HF Job log https://huggingface.co/jobs/Devya27/6b112c87219d723235d63870 (requires
  login; the available token lacks `job.read`) and the reported cost (about $0.05). The ML Intern conversation
  (share link https://huggingface.co/chat/r/a7W_0gW?leafId=8aad52c2-6e25-49c9-ad7d-7c33fef0cfc8) was read and
  cross-checked: see `evidence/ML_INTERN_PROVENANCE.md`.

## Deviations and limitations

1. The Bernoulli(1/2) design is read as centred and scaled, i.e. Rademacher, as (A2) requires mean-0 entries.
2. |N(0,5)| is read as variance 5.
3. The t(2) noise is not normalised; only the designs are.
4. Seeds are fixed (base 20261203), because the paper gives none.
5. The comparison is qualitative, as the paper has box plots only.
6. There is a single implementation; no second independent implementation was compared.
7. The built-in `validate --reps 3` command applies its checks to a single repetition (the last one run). A single rep fails them with probability
   0.49-0.77, and all 6 settings pass with probability 0.0019 (`evidence/validate_failure_analysis.txt`). It prints 11 FAIL lines and
   exits 1 (`evidence/validate_reps3_output.txt`), because single-repetition noise exceeds those thresholds. This is not a
   method failure: the aggregate versions of those checks over 1000 reps pass. An earlier version of this report listed
   this command as passing; that was wrong.

## Reproduce

```bash
pip install numpy scipy matplotlib
python verify_published_results.py --reruns 12
OMP_NUM_THREADS=1 python gd_inference_repro.py full --B 1000 --jobs 8 --outdir results
python gd_inference_repro.py analyze --results results/results.npz --outdir analysis
```

# Results Summary

- **Paper:** *Gradient Descent Inference in Empirical Risk Minimization*, arXiv:2412.09498v3.
- **Target:** Figure 1, middle column: debiased-GD 95% CIs have approximately nominal coordinatewise coverage.
- **Experiment:** 6 settings (squared and pseudo-Huber loss x Gaussian, t(10) and Rademacher designs), 50 iterations, B = 1000 reps, m = 1200, n = 1000.
- **Coverage:** the median per-rep coverage is 0.949-0.951 at t = 10, 20, 30, 40 and 50 in every setting (and at all t = 1..50). Quartiles are about 0.941 and 0.958.
- **Calibration:** the mean of empirical MSE / sigma_hat^2 is 0.996-1.008, and the QQ correlation at t = 50 is 0.9981-0.9996.
- **Verdict:** reproduced (claim supported). The comparison with the paper's box plots is qualitative.
- **Verification:** these numbers were recomputed from `results/results.npz`, and the full 6000-rep study was rerun independently on 2026-12-06. Coverage was identical in every cell (`runs/full_rerun_2026-12-06/`).
- **Caveats:** Bernoulli is read as Rademacher, |N(0,5)| as variance 5, and there is a single implementation. `validate --reps 3` exits 1: its per-rep thresholds fail by chance 49-77% of the time, and no bias appears on average (see `README.md`).

Repositories: https://huggingface.co/datasets/Devya27/gd-erm-fig1-repro and https://github.com/Devyanand27/gd-erm-fig1-coverage-reproduction

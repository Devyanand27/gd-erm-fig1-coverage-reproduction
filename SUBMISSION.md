# Submission text - arXiv:2412.09498v3, Figure 1 (middle column)

**Paper:** Gradient Descent Inference in Empirical Risk Minimization (Q. Han, X. Xu), arXiv:2412.09498v3

**Claim tested:** In linear regression (m=1200, n=1000, eta=0.3, 50 GD iterations, B=1000), the debiased gradient-descent 95% CIs (Eq. 4.4, variance Eq. 3.2) achieve approximately nominal coordinatewise coverage at iterations 10-50. This is tested for Gaussian, t(10) and Bernoulli designs, under squared loss with N(0,1) noise and pseudo-Huber loss with t(2) noise (Fig. 1, middle column).

**Verdict:** Reproduced (claim supported).

**Evidence:** Algorithm 1 and Eqs. (3.1)/(3.2)/(4.4) were implemented from the paper (no official code exists). In all 6 settings x 5 iterations, the median per-repetition coverage over 1000 repetitions is 0.949-0.951. Interquartile ranges are about 0.941-0.958, and the lowest single repetition is 0.898. The mean ratio of empirical MSE to estimated variance is 0.996-1.008, and the QQ correlation at t=50 is >= 0.998. All 30 cells are inside the pre-set band [0.93, 0.97].

**Verification:** An audit recomputed every reported number from the raw per-repetition outputs and confirmed that the 48 raw files match the merged results. The full study (6 settings x 1000 repetitions x 50 iterations) was then rerun independently from scratch. Coverage was identical in all 300,000 (setting, rep, iteration) cells, and all other outputs agreed to within 1.2e-14. The code was also checked line by line against the paper. The rerun uses the same implementation and seeds, so it confirms reproducibility, not a second implementation.

**Deviations / limitations:** Bernoulli(1/2) is read as centred Rademacher, as (A2) requires mean 0. |N(0,5)| is read as variance 5. The t(2) noise is not normalised. Seeds are fixed because the paper gives none. The comparison with the paper's box plots is qualitative. There is a single implementation. The built-in `validate --reps 3` sanity command exits 1. Its thresholds are checked on a single repetition, which fails them with probability 0.49-0.77 by chance alone. Averaged over 1000 repetitions there is no bias (mean error-to-variance ratio 0.998-1.008; bias within 1 SE of 0); this is documented, not relabelled as a pass.

**Original run (ML Intern):** https://huggingface.co/chat/r/a7W_0gW?leafId=8aad52c2-6e25-49c9-ad7d-7c33fef0cfc8

**Code and results:**
- GitHub: https://github.com/Devyanand27/gd-erm-fig1-coverage-reproduction
- Hugging Face: https://huggingface.co/datasets/Devya27/gd-erm-fig1-repro

**Reproduce:** `pip install numpy scipy matplotlib && python verify_published_results.py` (audit, ~1 min); full run: `OMP_NUM_THREADS=1 python gd_inference_repro.py full --B 1000 --jobs 8` (~8 min on 8 vCPU reported by ML Intern; 91 min on 2 vCPU in the audit rerun, `runs/full_rerun_2026-12-06/run_command.sh`).

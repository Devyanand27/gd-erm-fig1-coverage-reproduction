# Reproduction checklist: arXiv:2412.09498v3, Figure 1 (middle column)

Status key: **completed** (done, and evidence checked), **completed (reported)** (done by ML Intern, with evidence that is only partly checkable),
**incomplete**, **failed**, **not verifiable** (cannot be checked with the access available), **out of scope**.
"ML Intern" = original run, 2026-12-03 (https://huggingface.co/chat/r/a7W_0gW?leafId=8aad52c2-6e25-49c9-ad7d-7c33fef0cfc8).
"Audit" = this independent check and rerun, 2026-12-06.

## Steps the paper requires for the claim (Sec. 6.1-6.2, Fig. 1 middle)

| # | Step | Status | Who | Evidence |
|---|---|---|---|---|
| 1 | Data model: m=1200, n=1000, mu*_i ~ \|N(0,5)\|, mu^(0) ~ N(0,I_n) | completed | ML Intern; checked in audit | `gd_inference_repro.py` `sample_data`; \|N(0,5)\| read as variance 5 |
| 2 | Designs: sqrt(n)A with N(0,1), t(10), Bernoulli(1/2), each normalised to variance 1 | completed, with an interpretation | ML Intern | t(10) divided by sqrt(1.25); Bernoulli centred and scaled to Rademacher (see Interpretations) |
| 3 | Noise: N(0,1) for squared loss, t(2) for pseudo-Huber (delta=1) | completed | ML Intern | `sample_data`, `d1L`, `d11L`; t(2) unscaled |
| 4 | GD (2.1), eta=0.3, 50 iterations, no regulariser | completed | ML Intern; checked in audit | `run_rep` |
| 5 | Algorithm 1 (tau_hat, rho_hat), debiased iterate (3.1), variance (3.2), CI (4.4) | completed | ML Intern; line-by-line check in audit | `run_rep` vs paper p. 19-21, p. 25 |
| 6 | B = 1000 Monte-Carlo repetitions for each of the 6 settings | completed | ML Intern (HF Job 6b112c87219d723235d63870) | `results/results.npz`, 48 `task_*.npz` |
| 7 | **Independent full rerun of all 6 x 1000 reps** | **completed (this audit)** | Audit | `runs/full_rerun_2026-12-06/`: log (exit 0, 5480 s), raw outputs, comparison |
| 8 | Coverage at t = 10, 20, 30, 40, 50 (Fig. 1 middle box plots) | completed | ML Intern; recomputed in audit from both runs | `results/summary.json`, `runs/full_rerun_2026-12-06/summary.json` (identical rows) |
| 9 | Plots comparable to Fig. 1 middle | completed | ML Intern (`coverage_box_*.png`); audit added `results/fig1_middle_style.png` | the paper's own figure is compared by eye only |
| 10 | QQ normality at t=50 (Fig. 1 right; context only) | completed (context) | ML Intern; identical in rerun | `results/qq_t50.png`, `qq_corr` in `summary.json` |
| 11 | Fig. 1 left panel (generalisation error, CI length) | out of scope, not analysed | - | E_hat is stored in `results.npz` but not compared with the paper |

## Checks and documentation

| # | Item | Status | Evidence |
|---|---|---|---|
| A | Raw per-worker files combine into `results.npz` | completed (audit) | `evidence/verify_published_results_output.txt` C1 |
| B | `summary.json` recomputes from raw data | completed (audit) | C2 |
| C | Earlier claim "72 reps rerun, full study not rerun" | confirmed for the earlier audit: only `verify_published_results.py` C6 reruns (12) and spot checks (60) existed, and there was no full-run log. This rerun (step 7) closes the gap | `evidence/AUDIT.md`, previous HF commit a8ee79d |
| D | Full rerun reproduces the published results | completed (audit) | `runs/full_rerun_2026-12-06/compare_output.txt`: coverage identical in all 6 x 1000 x 50 cells; other arrays differ by <= 1.2e-14 (floating-point round-off) |
| E | `validate --reps 3` result | **fails (exit 1), explained** | `evidence/validate_reps3_output.txt`, `evidence/validate_failure_analysis.txt`. Single-rep thresholds that are too tight; not a method bug (see README) |
| F | ML Intern job logs (6b112715..., 6b112c87...) | not verifiable | the job pages need the owner's login; the token lacks `job.read` |
| G | Reported compute cost (~$0.05), wall time 8m23s | not verifiable | same reason |
| H | Second, independent implementation | incomplete (not done) | only one code base exists; the rerun checks determinism, not the correctness of the implementation |
| I | Sensitivity to the interpretations (uncentred Bernoulli, \|N(0,5)\| as SD 5) | incomplete (not run) | listed as limitations |
| J | License | incomplete | the owner must choose one |

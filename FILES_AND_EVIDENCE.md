# Files and Evidence Index

- Hugging Face: https://huggingface.co/datasets/Devya27/gd-erm-fig1-repro
- GitHub: https://github.com/Devyanand27/gd-erm-fig1-coverage-reproduction

Both repositories contain the same files.

| Path | Role | Status |
|---|---|---|
| `README.md` | Claim, verdict, results table, what was verified, deviations, reproduction | Updated in the 2026-12-06 audit |
| `REPORT.md` | Short reproduction report | Updated in the audit |
| `RESULTS_SUMMARY.md` | One-page result summary | Updated in the audit |
| `SUBMISSION.md` | Text for the submission form | Added in the audit |
| `gd_inference_repro.py` | Implementation (`validate` / `full` / `analyze`) | Original; only comments and one check label were corrected |
| `verify_published_results.py` | Audit checks C1-C6 on the stored results | Added in the audit |
| `plot_fig1_middle.py` | Paper-layout coverage figure from the stored data | Added in the audit |
| `results/results.npz` | Per-rep coverage, sigma_hat^2, MSE, bias, E_hat (1000 x 50 per setting), QQ samples | Original; verified |
| `results/task_<s>_<w>.npz` | 48 raw per-worker outputs | Original; verified equal to results.npz |
| `results/summary.json` | Medians, quartiles, min and max at t = 10..50, QQ correlations | Original; verified by recomputation |
| `results/coverage_box_squared.png`, `results/coverage_box_phuber.png`, `results/qq_t50.png` | Original plots | Original |
| `results/fig1_middle_style.png` | Coverage box plots in the paper's layout | Added in the audit, drawn from the stored data |
| `evidence/ML_INTERN_PROVENANCE.md` | Conversation claims vs. repository evidence | Added |
| `evidence/AUDIT.md` | Audit log: what was checked, how, and the outcome | Added |
| `evidence/verify_published_results_output.txt` | Output of `verify_published_results.py --reruns 12` (all pass) | Added |
| `evidence/validate_reps3_output.txt` | Output of `gd_inference_repro.py validate --reps 3` (exit 1, single-rep checks) | Added |
| `evidence/validate_failure_analysis.txt` | Per-rep failure rates of the validate thresholds and the aggregate bias tests | Added |
| `analyze_validate_failure.py`, `compare_full_rerun.py` | Scripts behind the two outputs above and the full-rerun comparison | Added |
| `runs/full_rerun_2026-12-06/` | Independent full rerun: command, log, environment, code hash, raw and merged outputs, summary, plots, comparison, verification | Added 2026-12-06 |
| `CHECKLIST.md` | Status of every paper step | Added |

## Not included, and why

- HF Job log https://huggingface.co/jobs/Devya27/6b112c87219d723235d63870 requires login. The available token
  lacks `job.read`, so the log was not inspected or copied.
- The raw ML Intern conversation is not copied here. It is public at https://huggingface.co/chat/r/a7W_0gW?leafId=8aad52c2-6e25-49c9-ad7d-7c33fef0cfc8
  and is summarised and cross-checked in `evidence/ML_INTERN_PROVENANCE.md`.
- The paper PDF is not redistributed; use https://arxiv.org/abs/2412.09498v3.

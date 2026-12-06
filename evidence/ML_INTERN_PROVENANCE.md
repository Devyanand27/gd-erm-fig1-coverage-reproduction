# ML Intern run: provenance cross-check (2026-12-06)

The original reproduction was run by Hugging Face ML Intern. Public share link to the conversation:
https://huggingface.co/chat/r/a7W_0gW?leafId=8aad52c2-6e25-49c9-ad7d-7c33fef0cfc8
The direct conversation URL (https://huggingface.co/chat/conversation/6b111a8ef8f71b9c9de6a22d) is private.

The share page loads anonymously (HTTP 200). It contains no `hf_` token strings; only the pattern was searched for, not secrets in general.

## Statements from the conversation, compared with the repository

| Conversation states | Repository / audit evidence | Agrees? |
|---|---|---|
| Final run on cpu-upgrade (8 vCPU) with `OMP_NUM_THREADS=1`, finished in 8m23s, pushed `bc8f002` | HF history: `bc8f002 results: summary.json` (2026-12-03 08:55 UTC), README `a657cd8` one minute later | yes (commit seen; runtime not checked) |
| First job 6b112715219d723235d62e52 was cancelled because unpinned BLAS threads caused a ~30x slowdown; rerun was 6b112c87219d723235d63870 | Job pages need login; the audit token lacks `job.read` | not checked |
| numpy==2.5.5 pinned | Audit used numpy 2.5.5; 72 exact-seed reruns matched bit-for-bit | yes |
| Squared-loss check constants used phi=5/6 by mistake; correct values are -0.36 and 7/phi=5.83 | The code checks -0.36 and 5.833, but the docstring still said -0.25 and 8.4 (now fixed) | yes, after the docstring fix |
| Single validation reps for squared loss showed emp_mse/sigma2 ~1.2, coverage ~0.93 | `validate --reps 3` prints FAIL lines (`validate_reps3_output.txt`) | yes; single-rep noise |
| A 100-rep run for squared-gauss gave mean coverage 0.949-0.952 and mean emp_mse/sigma2 0.977-1.01 at every t. The final message says "120 reps"; the pseudo-Huber leg of that run was killed | Over the stored 1000 reps: mean emp_mse/sigma2 0.996-1.008 (t=10,30,50) in all 6 settings | yes; the 1000-rep numbers supersede the 100/120-rep ones |
| sigma2_hat(1) "measured 5.91" | That was one validation rep; the 1000-rep mean is 5.83-5.84 | yes |
| Medians 0.949-0.951 in all 30 cells; QQ corr 0.998-0.9996 | Recomputed from results.npz: identical | yes |
| Cost ~$0.05 | Not checkable without billing/job access | not checked |

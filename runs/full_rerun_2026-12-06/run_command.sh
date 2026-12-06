#!/usr/bin/env bash
# Exact command used for the independent full rerun (2026-12-06, Lor sandbox, 2 vCPU, ~91 min).
# Run from the repository root; writes to a fresh directory.
set -euo pipefail
OUT=${1:-runs/full_rerun_local}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u gd_inference_repro.py full --B 1000 --jobs 2 --outdir "$OUT" | tee "$OUT.log"
python gd_inference_repro.py analyze --results "$OUT/results.npz" --outdir "$OUT"
python compare_full_rerun.py --published results/results.npz --rerun "$OUT/results.npz"
python verify_published_results.py --results "$OUT" --reruns 0

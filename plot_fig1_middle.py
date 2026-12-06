#!/usr/bin/env python3
"""Redraw the Fig. 1 (middle column) layout from the stored results (no simulation).

Same data as results/coverage_box_*.png, but laid out like the paper: box plots only at
t = 10, 20, 30, 40, 50, one box per design, labelled x-axis and a colour legend.
Output: results/fig1_middle_style.png
Usage: python plot_fig1_middle.py [--results results]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
a = ap.parse_args()
z = np.load(os.path.join(a.results, "results.npz"))
designs = [("bern", "Bernoulli(1/2) (Rademacher)", "#7b3fa0"),
           ("gauss", "Gaussian", "#f39c12"),
           ("t10", "t(10)", "#7fc8e8")]
fig, axes = plt.subplots(2, 1, figsize=(6.5, 7), sharex=True)
for ax, (loss, title) in zip(axes, [("squared", "Squared loss, N(0,1) noise"),
                                     ("phuber", "Pseudo-Huber loss (delta=1), t(2) noise")]):
    for i, (d, label, col) in enumerate(designs):
        cov = z[f"{loss}-{d}/cov"]
        ts = np.arange(10, 51, 10)
        bp = ax.boxplot([cov[:, t - 1] for t in ts], positions=ts + (i - 1) * 2.2, widths=2.0,
                        patch_artist=True, medianprops=dict(color="k"),
                        flierprops=dict(marker=".", markersize=2))
        for p in bp["boxes"]:
            p.set_facecolor(col)
        ax.plot([], [], "s", color=col, label=label)
    ax.axhline(0.95, color="r", ls="--", lw=1)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("coverage of 95% CIs (per rep)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
axes[-1].set_xticks(np.arange(10, 51, 10))
axes[-1].set_xticklabels([str(t) for t in range(10, 51, 10)])
axes[-1].set_xlabel("iteration t")
fig.suptitle("arXiv:2412.09498 Fig. 1 (middle) layout - B = 1000 reps, n = 1000 coords/rep", fontsize=10)
fig.tight_layout()
out = os.path.join(a.results, "fig1_middle_style.png")
fig.savefig(out, dpi=130)
print("wrote", out)

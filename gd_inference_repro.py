#!/usr/bin/env python3
"""
Reproduction of Figure 1 (middle column) of arXiv:2412.09498v3
"Gradient Descent Inference in Empirical Risk Minimization" (Han & Xu, NeurIPS 2026).

Claim under test (Fig. 1 middle, p. 28 + Sec. 6.1-6.2): the debiased gradient-descent
95% CIs (Eq. 4.4) attain ~95% coordinatewise coverage at iterations 10..50 for linear
regression under
  - squared loss with Gaussian noise, and
  - pseudo-Huber loss (delta = 1) with t(2) noise,
for three designs: N(0,1) (orange), t(10) (blue), Bernoulli(1/2) (purple),
all scaled to variance 1/n.

Setup (Sec. 6.1-6.2): m = 1200, n = 1000, mu*_i ~ |N(0,5)|, mu^(0) ~ N(0, I_n),
eta = 0.3, T = 50 iterations, B = 1000 Monte-Carlo repetitions.

Method implemented from the paper (no official code found):
  GD        mu^(t) = mu^(t-1) - eta_{t-1} A^T d1L_{t-1}(A mu^(t-1), Y)   (2.1), f = 0
  Alg 1     Lhat_k^(t)  = diag{ -eta_{s-1} d11L_{s-1}((A mu^(s-1))_k, Y_k) }_{s=1..t}
            tauhat_k^(t)= phi (I - Lhat_k O_t(rhohat^(t-1)))^{-1} Lhat_k
            tauhat^(t)  = mean_k tauhat_k^(t)
            rhohat^(t)  = I_t + (tauhat^(t) + I_t) O_t(rhohat^(t-1))     (P = Id => P' = 1)
            O_t(M): first row 0, M in rows 2..t / cols 1..t-1, last col 0  (Eq. 1.13)
  Debias    muhat_db^(t) = mu^(t-1) + omega_{t,.} @ {eta_{s-1} A^T d1L_{s-1}}   (3.1)
            omega^(t) = (tauhat^(t))^{-1}
  Variance  SigmaWhat = {phi eta_{r-1} eta_{s-1} <d1L_{r-1}, d1L_{s-1}>/m}_{r,s=1..t}
            sigma2_db^(t) = omega_{t,.} SigmaWhat omega_{t,.}^T               (3.2)
  CI        muhat_db^(t)_{l} +- z_{alpha/2} sigma_db^(t)                        (4.4)
            valid since the linear-model bias b_db^(t) = 1 exactly (Prop. 4.3).

Validation built in (independent derivations, not from the paper's figures).
NOTE (audit, 2026-12-06): `validate` applies the V2/V4 thresholds to single repetitions.
Per-rep fluctuations are larger than those thresholds, so `validate --reps 1` or `--reps 3`
prints some FAIL lines and exits 1 (see evidence/validate_reps3_output.txt). The aggregate
versions of these checks over all B = 1000 stored reps pass: verify_published_results.py.
Only comments and a check label were edited in the audit; run_rep and all numerics are unchanged.
  (V1) squared loss, t = 1:  tauhat[1,1] -> -phi*eta = -0.36 (phi = 1.2), rhohat[1,1] = 1,
       sigma2_db(1) = (Var(Z1 - Z0) + sigma_m^2)/phi = (1 + 5 + 1)/1.2 = 5.833,
       coverage(1) ~ 0.95.
  (V2) pseudo-Huber, t = 1: same quantities via 2-D Monte-Carlo reference
       (u = z - xi, z ~ N(0, Var(Z1-Z0)) = N(0,6), xi ~ t2):
       tau1 = -phi*eta*E[(1+u^2)^{-3/2}],
       sigma2_1 = E[u^2/(1+u^2)] / (phi * E[(1+u^2)^{-3/2}]^2).
  (V3) squared loss, all t: tauhat^(t) vs the closed-form population recursion
       tau^(t) = -phi*eta (I + eta O_t(rho^(t-1)))^{-1},
       rho^(t) = I + (tau^(t) + I) O_t(rho^(t-1))   (linear-Gaussian SE).
  (V4) every t, both losses: mean_l (muhat_db_l - mu*_l) ~ 0 and
       mean_l (muhat_db_l - mu*_l)^2 ~ sigma2_db^(t)  (end-to-end check).

Usage:
  python gd_inference_repro.py validate [--reps 3]
  python gd_inference_repro.py full --B 1000 --jobs 8 --outdir results
  python gd_inference_repro.py analyze --results results/results.npz --outdir analysis
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

Z975 = 1.959963984540054  # z_{0.025}, two-sided 95%
BASE_SEED = 20261203


@dataclass(frozen=True)
class Setting:
    name: str      # e.g. "squared-gauss"
    loss: str      # "squared" | "pseudohuber"
    design: str    # "gauss" | "t10" | "bern"
    m: int = 1200
    n: int = 1000
    eta: float = 0.3
    T: int = 50


SETTINGS = (
    [Setting(f"squared-{d}", "squared", d) for d in ("gauss", "t10", "bern")]
    + [Setting(f"phuber-{d}", "pseudohuber", d) for d in ("gauss", "t10", "bern")]
)


# ----------------------------------------------------------------------------- data
def sample_data(s: Setting, rng):
    """One Monte-Carlo repetition of the data, exactly per Sec. 6.1-6.2."""
    mu_star = np.abs(rng.standard_normal(s.n)) * np.sqrt(5.0)   # |N(0,5)|
    mu0 = rng.standard_normal(s.n)                              # N(0, I_n)
    if s.design == "gauss":
        A = rng.standard_normal((s.m, s.n)) / np.sqrt(s.n)
    elif s.design == "t10":
        # t(10) has variance 10/8 = 1.25; rescale to unit variance, then /sqrt(n)
        A = rng.standard_t(10, size=(s.m, s.n)) / np.sqrt(1.25 * s.n)
    elif s.design == "bern":
        # Bernoulli(1/2), centered and scaled to mean-0 unit-variance (A2) => Rademacher
        A = np.where(rng.random((s.m, s.n)) < 0.5, -1.0, 1.0) / np.sqrt(s.n)
    else:
        raise ValueError(s.design)
    if s.loss == "squared":
        xi = rng.standard_normal(s.m)          # N(0,1) noise
    elif s.loss == "pseudohuber":
        xi = rng.standard_t(2, size=s.m)       # t(2) noise (raw; loss gradient bounded)
    else:
        raise ValueError(s.loss)
    Y = A @ mu_star + xi
    return A, Y, mu_star, mu0


# ------------------------------------------------------------------------ losses
def d1L(loss, u):
    """d/dx L(x, y) with u = x - y, row-wise."""
    if loss == "squared":
        return u                                   # d/du u^2/2
    return u / np.sqrt(1.0 + u * u)                # pseudo-Huber delta=1


def d11L(loss, u):
    """d^2/dx^2 L(x, y) with u = x - y, row-wise."""
    if loss == "squared":
        return np.ones_like(u)
    return (1.0 + u * u) ** (-1.5)


def loss_val(loss, u):
    if loss == "squared":
        return 0.5 * u * u
    return np.sqrt(1.0 + u * u) - 1.0


# ------------------------------------------------- Algorithm 1 core (one rep)
def run_rep(s: Setting, rng):
    A, Y, mu_star, mu = sample_data(s, rng)
    m, n, eta, T = s.m, s.n, s.eta, s.T
    phi = m / n

    U = np.empty((T, n))        # U[t-1] = eta * A^T d1L(A mu^(t-1), Y) = mu^(t-1) - mu^(t)
    G1 = np.empty((T, m))       # G1[t-1] = d1L(A mu^(t-1), Y)
    G2 = np.empty((T, m))       # G2[t-1] = d11L(A mu^(t-1), Y)
    cov = np.empty(T)           # coordinatewise coverage of 95% CI at each t
    sig2 = np.empty(T)          # sigma_hat_db^2 at each t
    emp_mse = np.empty(T)       # mean_l (muhat_db_l - mu*_l)^2
    mean_bias = np.empty(T)     # mean_l (muhat_db_l - mu*_l)
    Ehat = np.empty(T)          # hat E_L^(t) via (3.6), H = L

    rho_prev = np.zeros((0, 0))     # rhohat^(t-1), starts empty (0x0)
    tau_last = None
    rho_last = None
    mu_db_last = None
    eye_t_cache = {}

    for t in range(1, T + 1):
        Amu = A @ mu                       # A mu^(t-1)
        u = Amu - Y
        g1 = d1L(s.loss, u)
        G1[t - 1] = g1
        G2[t - 1] = d11L(s.loss, u)
        step = eta * (A.T @ g1)
        U[t - 1] = step

        # ---- Algorithm 1 step 4: tauhat^(t) ----------------------------------
        Ldiag = -eta * G2[:t]              # (t, m): row s-1 = -eta_{s-1} d11L_{s-1,k}
        # X_k = (I - Lhat_k O_t(rho_prev))^{-1} Lhat_k by the row recursion
        #   X_{k,i,:} = L_{k,ii} ( e_i + sum_{j<i} rho_prev[i-2, j-1] X_{k,j,:} )
        X = np.zeros((t, t, m))
        for i in range(1, t + 1):
            acc = np.zeros((t, m))
            acc[i - 1, :] = 1.0
            if i > 1:
                acc += np.tensordot(rho_prev[i - 2, : i - 1], X[: i - 1], axes=([0], [0]))
            X[i - 1] = Ldiag[i - 1][np.newaxis, :] * acc
        tau = phi * X.mean(axis=2)         # (t, t), m-average; upper triangle 0

        # ---- Algorithm 1 step 5: rhohat^(t) (P = Id, so Phat = I_t) -----------
        Omat = np.zeros((t, t))
        if t > 1:
            Omat[1:, : t - 1] = rho_prev
        rho = np.eye(t) + (tau + np.eye(t)) @ Omat
        rho_prev = rho

        # ---- debiased iterate (3.1) and variance (3.2) ------------------------
        e_t = np.zeros(t)
        e_t[t - 1] = 1.0
        omega_row = np.linalg.solve(tau.T, e_t)        # = row t of tau^{-1}
        mu_db = mu + omega_row @ U[:t]

        Gip = G1[:t] @ G1[:t].T                        # <d1L_{r-1}, d1L_{s-1}>
        SigW = phi * eta * eta * Gip / m
        s2 = float(omega_row @ SigW @ omega_row)

        resid = mu_db - mu_star
        cov[t - 1] = np.mean(np.abs(resid) <= Z975 * np.sqrt(s2))
        sig2[t - 1] = s2
        emp_mse[t - 1] = np.mean(resid * resid)
        mean_bias[t - 1] = np.mean(resid)

        # ---- generalization-error estimate (3.6), H = L -----------------------
        Zhat = A @ (mu - step) + eta * (rho[t - 1, :] @ G1[:t])
        Ehat[t - 1] = np.mean(loss_val(s.loss, Zhat - Y))

        tau_last, rho_last, mu_db_last = tau, rho, mu_db
        mu = mu - step                  # GD update (2.1): mu^(t)

    qq = (mu_db_last[0] - mu_star[0]) / np.sqrt(sig2[-1])   # QQ sample at t = T, coord 1
    return dict(
        cov=cov, sig2=sig2, emp_mse=emp_mse, mean_bias=mean_bias, Ehat=Ehat,
        tau_last=tau_last, rho_last=rho_last, qq=qq,
    )


# ------------------------------------------------------- population closed forms
def pop_tau_rho_closed_form(s: Setting):
    """Population tau[t], rho[t] for the linear model with SQUARED loss:
    the state evolution is linear-Gaussian, so (from (5.4) with L11 = I and the
    Algorithm-1 rho recursion with P' = 1):
        tau^(t) = -phi*eta (I + eta O_t(rho^(t-1)))^{-1}
        rho^(t) = I + (tau^(t) + I) O_t(rho^(t-1))
    Design-independent (only phi, eta enter)."""
    phi, eta, T = s.m / s.n, s.eta, s.T
    taus, rhos = [], []
    rho_prev = np.zeros((0, 0))
    for t in range(1, T + 1):
        Omat = np.zeros((t, t))
        if t > 1:
            Omat[1:, : t - 1] = rho_prev
        tau = -phi * eta * np.linalg.inv(np.eye(t) + eta * Omat)
        rho = np.eye(t) + (tau + np.eye(t)) @ Omat
        taus.append(tau)
        rhos.append(rho)
        rho_prev = rho
    return taus, rhos


def phuber_t1_reference(phi, eta, n_mc=4_000_000, seed=7):
    """(V2): Monte-Carlo reference values for pseudo-Huber + t(2), t = 1."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_mc) * np.sqrt(6.0)   # Z^(1) - Z^(0), Var = 1 + sigma_mu*^2 = 6
    xi = rng.standard_t(2, size=n_mc)
    u = z - xi
    a = np.mean((1.0 + u * u) ** (-1.5))
    b = np.mean(u * u / (1.0 + u * u))
    tau1 = -phi * eta * a
    sig2 = b / (phi * a * a)
    return float(tau1), float(sig2)


# ------------------------------------------------------------------------- runner
def _worker(task):
    si, wi, n_workers, B, outdir = task
    s = SETTINGS[si]
    reps = (B + n_workers - 1) // n_workers
    lo, hi = wi * reps, min((wi + 1) * reps, B)
    cov = np.empty((hi - lo, s.T))
    sig2 = np.empty((hi - lo, s.T))
    emp = np.empty((hi - lo, s.T))
    bias = np.empty((hi - lo, s.T))
    ehat = np.empty((hi - lo, s.T))
    qq = np.empty(hi - lo)
    t0 = time.time()
    for b in range(lo, hi):
        rng = np.random.default_rng([BASE_SEED, si, b])
        r = run_rep(s, rng)
        j = b - lo
        cov[j] = r["cov"]; sig2[j] = r["sig2"]; emp[j] = r["emp_mse"]
        bias[j] = r["mean_bias"]; ehat[j] = r["Ehat"]; qq[j] = r["qq"]
    np.savez(
        os.path.join(outdir, f"task_{si}_{wi}.npz"),
        cov=cov, sig2=sig2, emp_mse=emp, mean_bias=bias, Ehat=ehat, qq=qq,
    )
    dt = time.time() - t0
    print(f"[worker] setting={s.name} chunk={wi} reps={hi - lo} "
          f"time={dt:.1f}s ({dt / max(hi - lo, 1):.2f}s/rep)", flush=True)


def run_full(B, n_jobs, outdir):
    os.makedirs(outdir, exist_ok=True)
    tasks = [(si, wi, n_jobs, B, outdir) for si in range(len(SETTINGS)) for wi in range(n_jobs)]
    t0 = time.time()
    with Pool(n_jobs) as pool:
        pool.map(_worker, tasks)
    print(f"[main] all tasks done in {time.time() - t0:.0f}s")

    res = {}
    for si, s in enumerate(SETTINGS):
        covs, sigs, emps, biases, ehs, qqs = [], [], [], [], [], []
        for wi in range(n_jobs):
            f = np.load(os.path.join(outdir, f"task_{si}_{wi}.npz"))
            covs.append(f["cov"]); sigs.append(f["sig2"]); emps.append(f["emp_mse"])
            biases.append(f["mean_bias"]); ehs.append(f["Ehat"]); qqs.append(f["qq"])
        res[s.name] = dict(
            cov=np.concatenate(covs), sig2=np.concatenate(sigs), emp_mse=np.concatenate(emps),
            mean_bias=np.concatenate(biases), Ehat=np.concatenate(ehs), qq=np.concatenate(qqs),
        )
    out = os.path.join(outdir, "results.npz")
    np.savez(out, **{f"{k}/{kk}": vv for k, d in res.items() for kk, vv in d.items()})
    print(f"[main] wrote {out}")
    return out


# ---------------------------------------------------------------------- validation
def validate(reps=3, B_ref=4_000_000):
    phi = SETTINGS[0].m / SETTINGS[0].n
    eta = SETTINGS[0].eta
    ok = True

    print(f"phi = m/n = {phi:.6f}, eta = {eta}")
    for s in SETTINGS:
        print(f"\n=== setting {s.name} (loss={s.loss}, design={s.design}) ===")
        for b in range(reps):
            rng = np.random.default_rng([BASE_SEED, SETTINGS.index(s), 10_000 + b])
            t0 = time.time()
            r = run_rep(s, rng)
            dt = time.time() - t0
            cov, sig2, emp, bias = r["cov"], r["sig2"], r["emp_mse"], r["mean_bias"]
            print(f"  rep {b}: {dt:.2f}s")
            print(f"    tau_hat[1,1]   = {r['tau_last'][0, 0]: .5f}")
            print(f"    rho_hat[1,1]   = {r['rho_last'][0, 0]: .5f}")
            print(f"    sigma2_hat(1)  = {sig2[0]: .4f}   coverage(1) = {cov[0]:.3f}")
            for t in (10, 30, 50):
                print(f"    t={t:2d}: cov={cov[t-1]:.3f}  sig2={sig2[t-1]:.4f}  "
                      f"emp_mse/sig2={emp[t-1] / sig2[t-1]:.4f}  mean_bias={bias[t-1]:+.4f}")

        checks = []
        if s.loss == "squared":
            checks.append((f"V1 tau_hat[1,1] ~ -phi*eta = {-phi * eta:.2f}",
                           abs(r["tau_last"][0, 0] + phi * eta) < 0.02))
            checks.append(("V1 rho_hat[1,1] = 1", r["rho_last"][0, 0] == 1.0))
            checks.append((f"V1 sigma2_hat(1) ~ 7/phi = {7/phi:.3f}",
                           abs(sig2[0] - 7 / phi) < 0.15 * 7 / phi))
            # V3: closed-form population tau recursion
            taus, _ = pop_tau_rho_closed_form(s)
            tau_last = r["tau_last"]
            rel = np.abs(tau_last - taus[-1]) / np.maximum(np.abs(taus[-1]), 1e-12)
            mrel = rel[np.tril_indices(s.T)].max()
            print(f"    V3 max rel err tau_hat vs pop closed form (t={s.T}): {mrel:.4f}")
            checks.append(("V3 tau_hat matches pop recursion (<15%)", mrel < 0.15))
        else:
            tau_ref, sig_ref = phuber_t1_reference(phi, eta, n_mc=B_ref)
            print(f"    V2 reference: tau1={tau_ref:.5f}  sigma2_1={sig_ref:.4f}")
            checks.append((f"V2 tau_hat[1,1] ~ {tau_ref:.4f}",
                           abs(r["tau_last"][0, 0] - tau_ref) < 0.05 * abs(tau_ref)))
            checks.append((f"V2 sigma2_hat(1) ~ {sig_ref:.3f}",
                           abs(sig2[0] / sig_ref - 1) < 0.08))
        for t in (10, 30, 50):
            checks.append((f"V4 t={t} emp_mse/sig2 ~ 1", abs(emp[t - 1] / sig2[t - 1] - 1) < 0.10))
            checks.append((f"V4 t={t} |mean_bias| small", abs(bias[t - 1]) < 0.5 * np.sqrt(emp[t - 1] / s.n) + 0.05))
        for name, passed in checks:
            print(f"    [{'PASS' if passed else 'FAIL'}] {name}")
            ok &= passed
    print("\nVALIDATION:", "ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


# ------------------------------------------------------------------------ analysis
def analyze(results_path, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    os.makedirs(outdir, exist_ok=True)
    z = np.load(results_path)
    names = sorted({k.split("/")[0] for k in z.files})
    T = z[f"{names[0]}/cov"].shape[1]

    rows = []
    print(f"\n{'setting':<16} {'t':>3} {'median':>7} {'q25':>7} {'q75':>7} {'min':>7} {'max':>7}")
    for name in names:
        cov = z[f"{name}/cov"]
        for t in range(10, T + 1, 10):
            c = cov[:, t - 1]
            med, q1, q3 = np.median(c), *np.percentile(c, [25, 75])
            rows.append(dict(setting=name, t=t, median=med, q25=q1, q75=q3,
                             min=c.min(), max=c.max()))
            print(f"{name:<16} {t:>3} {med:>7.4f} {q1:>7.4f} {q3:>7.4f} {c.min():>7.4f} {c.max():>7.4f}")

    # verdict per the claim's falsification rule
    bad = [(r["setting"], r["t"], r["median"]) for r in rows
           if not (0.93 <= r["median"] <= 0.97)]
    severe = [b for b in bad if b[2] < 0.92]

    # box plots (Fig. 1 middle-column replica): coverage dist over reps per iteration
    for group, losses in (("squared", ["squared-gauss", "squared-t10", "squared-bern"]),
                          ("phuber", ["phuber-gauss", "phuber-t10", "phuber-bern"])):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        positions, data, colors = [], [], []
        pal = {"gauss": "#ff7f0e", "t10": "#1f77b4", "bern": "#9467bd"}
        for i, name in enumerate(losses):
            cov = z[f"{name}/cov"]
            for t in range(1, T + 1):
                positions.append(t + (i - 1) * 0.27)
                data.append(cov[:, t - 1])
                colors.append(pal[name.split("-")[1]])
        bp = ax.boxplot(data, positions=positions, widths=0.22, showfliers=False,
                        patch_artist=True, medianprops=dict(color="k", lw=1.2))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        ax.axhline(0.95, color="r", ls="--", lw=1)
        ax.axhspan(0.93, 0.97, color="r", alpha=0.08)
        ax.set_xlabel("iteration t"); ax.set_ylabel("coverage of 95% CIs")
        ax.set_title(f"Debiased-GD CI coverage ({group} loss) - arXiv:2412.09498 Fig.1 middle replica")
        ax.set_ylim(0.80, 1.02)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, f"coverage_box_{group}.png"), dpi=150)
        plt.close(fig)

    # QQ plots at t = T, coordinate 1 across reps
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, name in zip(axes.ravel(), names):
        qq = np.sort(z[f"{name}/qq"])
        B = len(qq)
        p = (np.arange(1, B + 1) - 0.5) / B
        theo = norm.ppf(p)
        ax.plot(theo, qq, ".", ms=3)
        lim = max(3.0, np.abs(qq).max() * 1.05)
        ax.plot([-lim, lim], [-lim, lim], "r--", lw=1)
        corr = np.corrcoef(theo, qq)[0, 1]
        ax.set_title(f"{name}  corr={corr:.4f}  sd={qq.std():.3f}")
        ax.set_xlabel("N(0,1) quantiles"); ax.set_ylabel("observed")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "qq_t50.png"), dpi=150)
    plt.close(fig)

    summary = dict(rows=rows, outliers=bad, severe=severe,
                   qq_corr={n: float(np.corrcoef(norm.ppf((np.arange(1, len(z[f'{n}/qq']) + 1) - .5) / len(z[f'{n}/qq'])),
                                                np.sort(z[f'{n}/qq']))[0, 1]) for n in names})
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== VERDICT INPUTS ===")
    print("iterations with median coverage outside [0.93, 0.97]:", bad or "none")
    print("severe outliers (< 0.92):", severe or "none")
    print("QQ correlations at t=50:", summary["qq_corr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "full", "analyze"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--results", default="results/results.npz")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    if args.cmd == "validate":
        sys.exit(0 if validate(args.reps) else 1)
    elif args.cmd == "full":
        run_full(args.B, args.jobs, args.outdir)
    else:
        analyze(args.results, args.outdir)


if __name__ == "__main__":
    main()

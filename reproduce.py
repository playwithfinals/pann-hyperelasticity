"""Reproduce Section 4.1.2 of Linden et al. (2023): train on a tiny uniaxial dataset, test on everything else.

    python reproduce.py                 # full run: 30 restarts per model (~5 min on 1 CPU)
    python reproduce.py --restarts 5    # quick look (~1 min)
    python reproduce.py --method SLSQP  # the optimizer the paper used

Writes results/results.txt and results/pann_results.png.
"""
import argparse
import os

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pann.materials import training_set, unseen_sets, dataset, uniaxial, psi_nh
from pann.models import (H, N_NN, N_LV, psi_basic, psi_pann, stress)
from pann.train import energy_loss, lv_loss, fit_all, predict_S, mse_kpa2

PAPER = {"train": ("1.95e-1", "1.30e-4", "3.91e-5"),                  # paper Tables 1-2: LV / Basic / PANN
         "uniaxial (extrap)": ("9.43e4", "1.26e5", "6.21e2"),
         "biaxial": ("1.35e5", "6.24e5", "4.11e3"),
         "simple shear": ("8.06e5", "5.65e4", "1.58e-5")}
NAMES = ("LV", "Basic", "PANN")


def main(restarts, outdir, method):
    os.makedirs(outdir, exist_ok=True)
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(s)

    train, tests = training_set(), unseen_sets()
    sets = {"train": train, **{k: v[1] for k, v in tests.items()}}

    say(f"Training {restarts} random restarts per model with {method} ({len(train['F'])} uniaxial training points, {H} neurons)...")
    runs = {"LV": fit_all(lv_loss(train), N_LV, restarts, 0, method=method),
            "Basic": fit_all(energy_loss(psi_basic, train), N_NN, restarts, 100, method=method),
            "PANN": fit_all(energy_loss(psi_pann, train), N_NN, restarts, 200, method=method)}
    # runs[m] is sorted by training loss: index 0 = "best of N", exactly the paper's selection rule
    err = {m: {k: np.array([mse_kpa2(predict_S(m, t, d), d) for t, _ in runs[m]]) for k, d in sets.items()}
           for m in NAMES}

    say("\nStress error (MSE, kPa^2)")
    say(f"{'':20s}{'':22s}{'LV':>11s}{'Basic':>11s}{'PANN':>11s}")
    for k in sets:
        say(f"{k:20s}{f'median of {restarts} runs':22s}" + "".join(f"{np.median(err[m][k]):11.3g}" for m in NAMES))
        say(f"{'':20s}{'best-train-loss run':22s}" + "".join(f"{err[m][k][0]:11.3g}" for m in NAMES))
        say(f"{'':20s}{'paper':22s}" + "".join(f"{v:>11s}" for v in PAPER[k]))

    good = {m: int((err[m]["simple shear"] < 1).sum()) for m in NAMES}
    say("\nRuns with shear error below 1 kPa^2: " + ", ".join(f"{m} {good[m]}/{restarts}" for m in NAMES))

    # ---- exact-physics checks on every trained PANN
    I3 = jnp.eye(3)
    rng = np.random.default_rng(1)
    L = jnp.asarray(np.exp(rng.uniform(np.log(.1), np.log(10), (20000, 3))))   # random stretches 1/10 .. 10
    lam_s = jnp.asarray(np.logspace(-1, 1, 2000))                              # spherical states
    energy_at = jax.jit(jax.vmap(lambda t, l: psi_pann(t, jnp.diag(l ** 2)), in_axes=(None, 0)))
    T = [jnp.asarray(t) for t, _ in runs["PANN"]]
    e0 = max(abs(float(psi_pann(t, I3))) for t in T)
    s0 = max(float(jnp.max(jnp.abs(stress(psi_pann, t, I3)))) for t in T)
    emin = [min(float(energy_at(t, L).min()), float(energy_at(t, jnp.stack([lam_s] * 3, 1)).min())) for t in T]
    say(f"\nPhysics checks on all {restarts} trained PANNs")
    say(f"  max |energy at no stretch| : {e0:.1e}")
    say(f"  max |stress at no stretch| : {s0:.1e}")
    say(f"  min energy over 22000 sampled states : {min(emin):.3e}  ({sum(v >= -1e-12 for v in emin)}/{restarts} PANNs non-negative)")

    # ---- offset-data experiment (paper Fig. 3b): the data is NOT stress free at C = 1
    lo = np.r_[np.linspace(0.8, 1.0, 15), np.linspace(1.0, 2.0, 16)[1:]]
    off = dataset([uniaxial(x) for x in lo])
    off["S"] = off["S"].copy()
    off["S"][:, 0, 0] += 0.1                                                    # +100 kPa
    tb = fit_all(energy_loss(psi_basic, off), N_NN, 8, 300, method=method)[0][0]
    tp = fit_all(energy_loss(psi_pann, off), N_NN, 8, 400, method=method)[0][0]
    say("\nTrained on data with +100 kPa offset -> stress S11 at the undeformed state")
    say(f"  Basic NN : {1e3 * float(stress(psi_basic, jnp.asarray(tb), I3)[0, 0]):9.3f} kPa   (not stress free)")
    say(f"  PANN     : {1e3 * float(stress(psi_pann, jnp.asarray(tp), I3)[0, 0]):9.3f} kPa   (zero by construction)")

    # ---- figure (paper Fig. 4): thick = lowest training loss, thin = every run
    P_of = lambda S, d: np.einsum("nij,njk->nik", d["F"], S)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    cases = [("Uniaxial pull: stretch $\\lambda_1$", tests["uniaxial (extrap)"], (0, 0)),
             ("Biaxial pull: stretch $\\lambda_1$", tests["biaxial"], (0, 0)),
             ("Simple shear: $\\gamma$", tests["simple shear"], (0, 1))]
    col = {"Basic": "tab:orange", "PANN": "tab:blue"}
    for j, (title, (x, d), (p, q)) in enumerate(cases):
        truth = 1e3 * P_of(d["S"], d)[:, p, q]
        for m in ("Basic", "PANN"):
            for i, (t, _) in enumerate(runs[m]):
                y = 1e3 * P_of(predict_S(m, t, d), d)[:, p, q]
                ax[0, j].plot(x, y, color=col[m], lw=2.2 if i == 0 else .8, alpha=1 if i == 0 else .35,
                              label=f"{m} (lowest training loss)" if i == 0 else None)
        ax[0, j].plot(x, truth, "k--", lw=1.5, label="true Neo-Hooke")
        ax[0, j].set_ylim(truth.min() - .3 * np.ptp(truth) - 1, truth.max() + .3 * np.ptp(truth) + 1)
        ax[0, j].set_xlabel(title)
        ax[0, j].set_ylabel("stress $P_{%d%d}$ (kPa)" % (p + 1, q + 1))
        e_true = 1e3 * np.array([psi_nh(C) for C in d["C"]])
        ax[1, j].plot(x, e_true, "k--", lw=1.5, label="true Neo-Hooke")
        for m, psi in (("Basic", psi_basic), ("PANN", psi_pann)):
            t0 = jnp.asarray(runs[m][0][0])
            e = 1e3 * np.array(jax.vmap(lambda c: psi(t0, c))(jnp.asarray(d["C"])))
            ax[1, j].plot(x, e, color=col[m], lw=2.2, label=f"{m} (lowest training loss)")
        ax[1, j].set_ylim(-0.05 * e_true.max(), 1.3 * e_true.max())
        ax[1, j].set_xlabel(title)
        ax[1, j].set_ylabel("stored energy (kJ per m$^3$)")
    ax[0, 0].axvspan(0.8, 1.1, color="g", alpha=.15, label="training range")
    ax[0, 0].legend()
    ax[1, 0].legend()
    fig.suptitle(f"Trained only on uniaxial data with stretch 0.8 to 1.1 (green). Thick = lowest training loss, thin = all {restarts} runs")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "pann_results.png"), dpi=130)
    with open(os.path.join(outdir, "results.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    say(f"\nSaved {outdir}/pann_results.png and {outdir}/results.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--restarts", type=int, default=30, help="random restarts per model (paper: best of 30)")
    ap.add_argument("--method", default="L-BFGS-B", choices=["L-BFGS-B", "SLSQP"], help="optimizer")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    main(a.restarts, a.outdir, a.method)

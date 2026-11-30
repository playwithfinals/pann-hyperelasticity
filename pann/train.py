"""Training (paper Sec. 3.4): minimise the stress MSE (Eq. 57), restart from random weights, keep all runs."""
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from .models import stress, psi_basic, psi_pann, lv_P


def energy_loss(psi, d):
    """Mean over samples of ||S_model - S_data||_F^2 -- the energy itself is never shown to the net."""
    C, S = jnp.asarray(d["C"]), jnp.asarray(d["S"])

    def loss(t):
        Sp = jax.vmap(lambda c: stress(psi, t, c))(C)
        return jnp.mean(jnp.sum((Sp - S) ** 2, axis=(1, 2)))
    return loss


def lv_loss(d):
    F, P = jnp.asarray(d["F"]), jnp.asarray(d["P"])
    return lambda t: jnp.mean(jnp.sum((jax.vmap(lambda f: lv_P(t, f))(F) - P) ** 2, axis=(1, 2)))


OPTIONS = {"L-BFGS-B": dict(maxiter=4000, maxfun=8000, ftol=1e-18, gtol=1e-12, maxcor=30),
           "SLSQP": dict(maxiter=4000, ftol=1e-18)}          # SLSQP is the optimizer the paper used


def fit_all(loss, n_par, restarts, seed, scale=0.7, method="L-BFGS-B"):
    """Train from `restarts` random starts. Returns [(params, train_loss), ...], best first."""
    vg = jax.jit(jax.value_and_grad(loss))
    f = lambda x: tuple(np.asarray(o, dtype=np.float64) for o in vg(jnp.asarray(x)))
    out = []
    for r in range(restarts):
        x0 = np.random.default_rng(seed + r).normal(0, scale, n_par)
        res = minimize(f, x0, jac=True, method=method, options=OPTIONS[method])
        out.append((res.x, res.fun))
    return sorted(out, key=lambda o: o[1])


def predict_S(name, t, d):
    """Second Piola-Kirchhoff stress predicted by model 'LV', 'Basic' or 'PANN'."""
    if name == "LV":
        P = np.array(jax.vmap(lambda f: lv_P(t, f))(jnp.asarray(d["F"])))
        return np.linalg.solve(d["F"], P)                         # S = F^-1 P
    psi = psi_basic if name == "Basic" else psi_pann
    return np.array(jax.vmap(lambda c: stress(psi, jnp.asarray(t), c))(jnp.asarray(d["C"])))


def mse_kpa2(Sp, d):
    """Paper Eq. 57 in kPa^2 (our internal unit is MPa)."""
    return 1e6 * np.mean(np.sum((Sp - d["S"]) ** 2, axis=(1, 2)))

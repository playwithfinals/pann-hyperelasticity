"""The three models of the paper's Section 4.1: LV (no physics), Basic, and the PANN.

Every energy model is a function psi(theta, C) -> scalar, where theta is a flat parameter vector
and C = F^T F is the right Cauchy-Green tensor.  Stress comes from autograd: S = 2 dpsi/dC.
"""
import jax
import jax.numpy as jnp

sp = jax.nn.softplus
H = 4                  # neurons in the one hidden layer (paper Sec. 4.1)
N_NN = 6 * H           # params of the energy nets: a (4xH), b (H), w (H)
N_LV = 19 * H + 9      # params of the plain F -> P net


def invariants(C):
    """I1, I2, I3 and the extra input I*1 = -2J (paper Eq. 16 and Sec. 3.2)."""
    I1 = jnp.trace(C)
    I2 = 0.5 * (I1**2 - jnp.trace(C @ C))     # = trace(cof C)
    I3 = jnp.linalg.det(C)
    return jnp.array([I1, I2, I3, -2 * jnp.sqrt(I3)])


I_ID = invariants(jnp.eye(3))                 # the invariants of "no deformation"


def unpack_nn(t):
    return t[:4 * H].reshape(4, H), t[4 * H:5 * H], t[5 * H:6 * H]


def nn_energy(t, I, convex):
    """One hidden layer, softplus (paper Eq. 25).  convex=True makes all weights >= 0 (Eq. 27),
    which together with softplus (convex + increasing) makes the network convex in the invariants."""
    a, b, w = unpack_nn(t)
    if convex:
        a, w = sp(a), sp(w)
    return w @ sp(I @ a + b)


def stress_norm_const(t):
    """The constant n of paper Eq. 38 (weighted sum of d psi_NN / d invariants at C = 1)."""
    g = jax.grad(lambda I: nn_energy(t, I, True))(I_ID)
    return 2 * (g[0] + 2 * g[1] + g[2] - g[3])       # dI*1/dI3 = -1 at C = 1


def growth(J):
    """Paper Eq. 32: pushes energy to infinity when volume goes to 0 or infinity."""
    return (J + 1 / J - 2) ** 2


def psi_basic(t, C):
    """'Basic conditions' model: energy-based, invariant-based, no convexity, no extra terms."""
    return nn_energy(t, invariants(C), False) - nn_energy(t, I_ID, False)


def psi_pann(t, C):
    """The PANN, paper Eq. 30: convex NN + growth + stress normalization + energy normalization."""
    J = jnp.sqrt(jnp.linalg.det(C))
    return (nn_energy(t, invariants(C), True)
            + growth(J)
            - stress_norm_const(t) * (J - 1)
            - nn_energy(t, I_ID, True))


def stress(psi, t, C):
    """S = 2 dpsi/dC, symmetrised (jax differentiates w.r.t. all 9 entries of C)."""
    G = jax.grad(lambda c: psi(t, c))(C)
    return G + G.T


def lv_P(t, F):
    """'LV' model, paper Eq. 58: a plain network F -> P, knows no physics at all."""
    W1 = t[:9 * H].reshape(9, H)
    b1 = t[9 * H:10 * H]
    W2 = t[10 * H:19 * H].reshape(H, 9)
    b2 = t[19 * H:19 * H + 9]
    return (b2 + sp(F.reshape(9) @ W1 + b1) @ W2).reshape(3, 3)

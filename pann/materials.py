"""The 'true' material (compressible Neo-Hooke, paper Eq. 19-20) and the load cases.

Units: MPa.  E = 1 MPa, nu = 0.3, exactly as in the paper.
"""
import numpy as np
import jax.numpy as jnp
from scipy.optimize import brentq

E, NU = 1.0, 0.3
MU = E / (2 * (1 + NU))
LAM = E * NU / ((1 + NU) * (1 - 2 * NU))


def S_nh(C):
    """Second Piola-Kirchhoff stress of Neo-Hooke, paper Eq. 20 (numpy, one 3x3 tensor)."""
    I3 = np.linalg.det(C)
    cof = I3 * np.linalg.inv(C).T
    return MU * np.eye(3) + (LAM / 2 - (2 * MU + LAM) / (2 * I3)) * cof


def psi_nh(C):
    """Neo-Hooke energy density, paper Eq. 19 (jax, differentiable)."""
    I1, I3 = jnp.trace(C), jnp.linalg.det(C)
    return 0.5 * (MU * (I1 - jnp.log(I3) - 3) + LAM / 2 * (I3 - jnp.log(I3) - 1))


# --- deformation gradients F for the three load cases -------------------------------------
def uniaxial(l1):
    """Pull in x1 by l1; the sideways stretch l2 is found so the sideways stress is zero."""
    l2 = brentq(lambda x: S_nh(np.diag([l1**2, x**2, x**2]))[1, 1], 0.05, 3)
    return np.diag([l1, l2, l2])


def biaxial(l1):
    """Pull equally in x1 and x2; the thickness stretch makes the x3 stress zero."""
    l3 = brentq(lambda x: S_nh(np.diag([l1**2, l1**2, x**2]))[2, 2], 0.05, 3)
    return np.diag([l1, l1, l3])


def shear(g):
    """Simple shear by amount g (paper Eq. 63)."""
    return np.array([[1, g, 0], [0, 1, 0], [0, 0, 1.0]])


def dataset(Fs):
    """Turn a list of F into a dict with F, C = F^T F, true S, and true P = F S."""
    F = np.array(Fs)
    C = np.einsum("nji,njk->nik", F, F)
    S = np.array([S_nh(c) for c in C])
    return dict(F=F, C=C, S=S, P=np.einsum("nij,njk->nik", F, S))


def training_set():
    """15 uniaxial points, stretch 0.8 ... 1.1 (the paper's 'narrow range')."""
    l = np.r_[np.linspace(0.8, 1.0, 8), np.linspace(1.0, 1.1, 8)[1:]]
    return dataset([uniaxial(x) for x in l])


def unseen_sets():
    """What the models have never seen: long uniaxial pull, biaxial, simple shear."""
    l_u = np.linspace(1.1, 4.0, 60)[1:]
    l_b = np.linspace(0.8, 2.0, 50)
    g_s = np.linspace(0.0, 2.0, 50)
    return {
        "uniaxial (extrap)": (l_u, dataset([uniaxial(x) for x in l_u])),
        "biaxial": (l_b, dataset([biaxial(x) for x in l_b])),
        "simple shear": (g_s, dataset([shear(x) for x in g_s])),
    }

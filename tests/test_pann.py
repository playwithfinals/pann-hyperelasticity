"""Sanity tests: the physics claims of the paper, checked numerically."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from pann import materials, models, train


def rand_theta(seed, n=models.N_NN, scale=1.0):
    return jnp.asarray(np.random.default_rng(seed).normal(0, scale, n))


def rand_C(seed):
    F = np.eye(3) + 0.3 * np.random.default_rng(seed).normal(size=(3, 3))
    assert np.linalg.det(F) > 0
    return jnp.asarray(F.T @ F)


def test_neo_hooke_stress_is_the_derivative_of_its_energy():
    for s in range(5):
        C = rand_C(s)
        np.testing.assert_allclose(materials.S_nh(np.array(C)), 2 * np.array(jax.grad(materials.psi_nh)(C)), atol=1e-10)


def test_neo_hooke_is_normalised():
    assert float(materials.psi_nh(jnp.eye(3))) == pytest.approx(0, abs=1e-14)
    np.testing.assert_allclose(materials.S_nh(np.eye(3)), 0, atol=1e-14)


def test_load_cases_have_the_right_free_surfaces():
    for l in (0.8, 1.3, 3.9):
        P = materials.dataset([materials.uniaxial(l)])["P"][0]
        assert abs(P[1, 1]) < 1e-9 and abs(P[2, 2]) < 1e-9
        Pb = materials.dataset([materials.biaxial(l)])["P"][0]
        assert abs(Pb[2, 2]) < 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_pann_is_normalised_for_ANY_weights(seed):
    """Exact by construction -- no training needed."""
    t = rand_theta(seed)
    assert abs(float(models.psi_pann(t, jnp.eye(3)))) < 1e-12
    assert float(jnp.max(jnp.abs(models.stress(models.psi_pann, t, jnp.eye(3))))) < 1e-12


def test_basic_model_is_NOT_stress_free_in_general():
    """...which is the whole point of the paper's normalization term."""
    assert float(jnp.max(jnp.abs(models.stress(models.psi_basic, rand_theta(0), jnp.eye(3))))) > 1e-3


@pytest.mark.parametrize("seed", range(3))
def test_objectivity_isotropy_and_symmetric_stress(seed):
    t, C = rand_theta(seed), rand_C(seed)
    Q, _ = np.linalg.qr(np.random.default_rng(seed + 50).normal(size=(3, 3)))
    Q = jnp.asarray(Q)                                          # random rotation/reflection
    for psi in (models.psi_basic, models.psi_pann):
        assert float(psi(t, Q @ C @ Q.T)) == pytest.approx(float(psi(t, C)), rel=1e-10, abs=1e-10)
        S = models.stress(psi, t, C)
        np.testing.assert_allclose(S, S.T, atol=1e-12)
        np.testing.assert_allclose(models.stress(psi, t, Q @ C @ Q.T), Q @ S @ Q.T, atol=1e-9)


def test_pann_is_polyconvex():
    """psi = Phi(F, cof F, det F) with Phi convex: check midpoint convexity of Phi on random triples."""
    def phi(t, F, K, J):
        I = jnp.array([jnp.sum(F**2), jnp.sum(K**2), J**2, -2 * J])
        return (models.nn_energy(t, I, True) + models.growth(J) - models.stress_norm_const(t) * (J - 1))

    rng = np.random.default_rng(0)
    for s in range(5):
        t = rand_theta(s)
        for _ in range(200):
            a = [rng.normal(size=(3, 3)), rng.normal(size=(3, 3)), rng.uniform(0.2, 3)]
            b = [rng.normal(size=(3, 3)), rng.normal(size=(3, 3)), rng.uniform(0.2, 3)]
            mid = [(x + y) / 2 for x, y in zip(a, b)]
            lhs = float(phi(t, *map(jnp.asarray, mid)))
            rhs = 0.5 * (float(phi(t, *map(jnp.asarray, a))) + float(phi(t, *map(jnp.asarray, b))))
            assert lhs <= rhs + 1e-9


def test_pann_energy_blows_up_at_extreme_volumes():
    """Switch the network off (output weights ~ 0) so ONLY the analytic growth term is left."""
    t = np.zeros(models.N_NN)
    t[5 * models.H:] = -50.0                                    # softplus(-50) ~ 2e-22
    t = jnp.asarray(t)
    e = lambda J: float(models.psi_pann(t, jnp.eye(3) * J ** (2 / 3)))
    assert e(1e-3) > 1e5          # crushed to ~0 volume   -> energy huge
    assert e(100.0) > 5e3         # blown up 100x in volume -> energy huge
    assert e(1.0) == pytest.approx(0, abs=1e-12)


def test_training_a_pann_end_to_end():
    d = materials.training_set()
    t, loss = train.fit_all(train.energy_loss(models.psi_pann, d), models.N_NN, 1, 200)[0]
    assert 1e6 * loss < 1e-1                                    # fits 15 points to < 0.1 kPa^2
    assert abs(float(models.psi_pann(jnp.asarray(t), jnp.eye(3)))) < 1e-12
    shear = materials.unseen_sets()["simple shear"][1]
    assert train.mse_kpa2(train.predict_S("PANN", t, shear), shear) < 1e3   # sane shear extrapolation

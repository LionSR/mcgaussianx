"""Both registers sampled, against Wick's theorem for the register that was traced before."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gaussianx.operator.local import local_value
from gaussianx.vqs.conditional import Amplitude, Conditional, FermiGibbs, PairTarget

import mcgaussianx as mc
from mcgaussianx.gauge import SU2, U1, GaugeLattice, GaugeMatter, KogutSusskind


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def occupations(modes, number):
    rows = itertools.combinations(range(modes), number)
    return jnp.asarray([np.isin(np.arange(modes), r).astype(int) for r in rows])


@pytest.mark.parametrize("group", [U1(), SU2()], ids=["U1", "SU2"])
def test_mean_over_occupations_is_wicks_theorem(group):
    """Fermions in a gauge field on one plaquette, with all terms of the Hamiltonian and links that stay fixed."""
    lattice = GaugeLattice((2, 2), periodic=False, group=group)
    occupied = ((1, 2), (0, 3)) if group == U1() else ((1, 2),)
    mu = jnp.array([0.2, -0.1])[: len(occupied)]
    H = KogutSusskind(lattice, *map(jnp.asarray, (0.7, 1.1, 0.8, 0.3)), mu)
    state = GaugeMatter(lattice, occupied, degree=3).state(hopping=0.7, flux=0.4)
    theta = lattice.random(jax.random.key(3))

    joint = mc.sample_both(state, x="link")
    one = occupations(4 * group.colors, 2 * group.colors)
    n = jnp.asarray([jnp.concatenate(rows) for rows in itertools.product(*[one] * len(occupied))])
    x = {"link": jnp.tile(theta, (len(n), *[1] * theta.ndim)), "fermion": n}
    weight = jnp.exp(jax.vmap(joint.log_probability)(x))
    np.testing.assert_allclose(jnp.sum(weight), jnp.exp(state.log_probability(theta)), rtol=1e-12)
    mean = weight @ local_value(H.sampled(), joint, x) / jnp.sum(weight)
    np.testing.assert_allclose(mean, H.local(state, theta), rtol=1e-10)


def gaussian(width, x):
    return -width * jnp.sum(x**2)


def pairing(params, x):
    a = params * (1 + 1j * x[0])
    return a - a.T


def test_paired_state_factor_and_refusals():
    a = jax.random.normal(jax.random.key(0), (4, 4))
    state = Conditional(Amplitude(jnp.asarray(0.5), gaussian), PairTarget(), a, pairing)
    x = jnp.array([0.4])
    norm = 1.0  # the vacuum
    for pairs in (1, 2):
        joint = mc.sample_both(state, x="x", pairs=pairs)
        n = occupations(4, 2 * pairs)
        ps = jax.vmap(joint.log_probability)({"x": jnp.tile(x, (len(n), 1)), "fermion": n})
        norm += jnp.sum(jnp.exp(ps - state.control.log_probability(x)))
    overlap = state.log_probability(x) - state.control.log_probability(x)
    np.testing.assert_allclose(jnp.log(norm), overlap, rtol=1e-12)

    c = {"x": x, "fermion": jnp.array([1, 0, 1, 0])}
    factor = lambda q, c: q * c["x"][0] * c["fermion"][0]
    dressed = mc.sample_both(state, x="x", pairs=1, factor=factor, params=jnp.asarray(2.0))
    plain = mc.sample_both(state, x="x", pairs=1)
    np.testing.assert_allclose(dressed.log_probability(c) - plain.log_probability(c), 1.6)

    with pytest.raises(ValueError, match="pairs"):
        mc.sample_both(state)
    with pytest.raises(TypeError, match="FermiGibbs"):
        mc.sample_both(Conditional(state.control, FermiGibbs(jnp.eye(2)), a, pairing))

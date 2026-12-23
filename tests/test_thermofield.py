"""Purified thermal states: the free limit, and sampling, against sums over the canonical ensemble."""

import gaussianx as ng
import jax
import jax.numpy as jnp
import numpy as np
import pytest

nk = pytest.importorskip("netket")

import mcgaussianx as mc  # noqa: E402
from mcgaussianx import models, netket  # noqa: E402

nn = pytest.importorskip("flax.linen")


class Silent(nn.Module):
    """A network whose output starts at zero."""

    size: int

    @nn.compact
    def __call__(self, x):
        return nn.Dense(self.size, kernel_init=nn.initializers.zeros, param_dtype=float)(x)


def test_free_fermions_in_the_canonical_ensemble():
    r"""Without corrections the physical layer is in $e^{-\beta H_0}$ at fixed populations."""
    with jax.enable_x64():
        rng = np.random.default_rng(0)
        h = rng.normal(size=(4, 4))
        h = h + h.T
        beta, U = 0.8, np.array([1.0, 2.0, 0.5, 3.0])
        energies, V = np.linalg.eigh(h)
        phi = jnp.asarray((V * np.exp(-beta * energies / 2)) @ V.T)
        model = models.NeuralThermofield(jnp.stack((phi, phi)), Silent(32))
        edges = [(0, 1), (1, 2), (2, 3)]
        sampler = netket.thermofield_sampler(4, 2, 1, edges, n_chains=512, sweep_size=12)
        state = nk.vqs.MCState(sampler, model, n_samples=2**15, n_discard_per_chain=20, seed=1, sampler_seed=2)

        double = np.zeros((8, 8))
        double[:4, :4] = h
        H = ng.operator.Hubbard(jnp.asarray(double), jnp.asarray(np.r_[U, np.zeros(4)]))
        sampled = state.expect(netket.to_netket(H, sampler.hilbert))

        small = netket.fermions(4, 2, 1)
        free = netket.to_netket(ng.operator.Hubbard(jnp.asarray(h), 0.0), small).to_dense()
        full = netket.to_netket(ng.operator.Hubbard(jnp.asarray(h), jnp.asarray(U)), small).to_dense()
        w, Q = np.linalg.eigh(free)
        rho = (Q * np.exp(-beta * w)) @ Q.T
        exact = np.trace(rho @ full) / np.trace(rho)
        x = np.asarray(state.samples).reshape(-1, 2, 2, 4)
        assert (x.sum(-1) == np.array([[2, 2], [1, 1]])).all()
        assert sampled.error_of_mean < 0.03
        assert abs(sampled.mean - exact) < 5 * sampled.error_of_mean


class Table:
    """One real parameter per configuration, so that the projection loses nothing."""

    def __init__(self, space):
        self.space = space

    def apply(self, variables, x):
        return variables["params"]["log"][self.space.states_to_numbers(x)] + 0j


@pytest.mark.parametrize("power", [2.0, 1.0])
def test_imaginary_time_step_with_importance_weights(power):
    r"""A step moves $\ln\psi$ along $-(H\psi/\psi-E)$, whatever distribution the samples follow."""
    with jax.enable_x64():
        space = nk.hilbert.Spin(0.5, 3)
        H = nk.operator.Ising(space, nk.graph.Chain(3), h=1.0)
        log = jnp.asarray(0.4 * np.random.default_rng(0).normal(size=8))
        psi, dense = np.exp(np.asarray(log)), H.to_dense().real
        energy = psi @ dense @ psi / (psi @ psi)
        # Counts proportional to |psi|^power stand for a large sample.
        counts = np.round(4000 * psi**power / np.sum(psi**power)).astype(int)
        x = jnp.asarray(np.repeat(space.all_states(), counts, axis=0))
        new, velocity, estimate = mc.imaginary_time_step(
            Table(space), {"log": log}, H.to_jax_operator(), x, 0.01, power=power, shift=1e-10
        )
        moved = np.asarray(new["log"] - log)
        expected = -0.01 * (dense @ psi / psi - energy)
        np.testing.assert_allclose(moved - moved.mean(), expected - expected.mean(), atol=2e-4)
        np.testing.assert_allclose(estimate.energy, energy, atol=5e-3)
        # An exact guess is kept, also with too few samples to determine the flow.
        few = jnp.asarray(space.all_states()[:3])
        exact = {"log": jnp.asarray(expected / 0.01)}
        _, kept, _ = mc.imaginary_time_step(
            Table(space), {"log": log}, H.to_jax_operator(), few, 0.01, power=power, guess=exact
        )
        np.testing.assert_allclose(kept["log"], exact["log"], atol=1e-10)
        np.testing.assert_allclose(0.01 * velocity["log"], moved, atol=1e-10)

r"""Z2 gauge links coupled to fermions choose half a flux quantum per plaquette.

Fermions at half filling hop on a square lattice, $H=-\sum_{\langle ij\rangle}\tau_{ij}(c_i^\dagger c_j+\mathrm{h.c.})$, with a
classical link variable $\tau=\pm1$. Lieb proved that the ground state has flux pi through every
plaquette (Phys. Rev. Lett. 73, 2158 (1994)). The chain starts from random links and cools down.

    python examples/gauge_links.py        # half a minute on a laptop
"""

import jax
import jax.numpy as jnp
import numpy as np

import mcgaussianx as mc

jax.config.update("jax_enable_x64", True)
L = 4
site = np.arange(L * L).reshape(L, L)
links = np.array([(i, j) for axis in (0, 1) for i, j in zip(site.ravel(), np.roll(site, -1, axis).ravel())])


def hopping(params, tau):
    h = jnp.zeros((L * L, L * L)).at[links[:, 0], links[:, 1]].add(-tau)
    return h + h.T


def flux(tau):
    """Mean over plaquettes of the product of their four links; -1 is flux pi."""
    down, right = tau.reshape(2, L, L)
    return jnp.mean(down * jnp.roll(down, -1, 1) * right * jnp.roll(right, -1, 0))


def zero_temperature(h):
    return np.minimum(np.linalg.eigvalsh(h), 0).sum() / L**2


def uniform_flux(phase, boundary):
    """Energy per site of links with the same flux everywhere and a sign on the two boundaries."""
    down, right = np.ones((L, L)), np.ones((L, L))
    down[:, 1::2] *= phase
    down[-1] *= boundary[0]
    right[:, -1] *= boundary[1]
    return zero_temperature(np.asarray(hopping(None, jnp.asarray(np.concatenate((down.ravel(), right.ravel()))))))


sampler = mc.Metropolis([mc.LocalSweep(mc.flip(), links)])
start = jnp.asarray(np.random.default_rng(0).choice([-1.0, 1.0], (16, len(links))))
for T in (0.4, 0.2, 0.1, 0.07):
    # No level exceeds the coordination number 4.
    state = mc.ClassicalField(jnp.asarray(1 / T), jnp.asarray(0.0), None, hopping).with_contour(4.0, 1e-5)
    chains = sampler.init(jax.random.key(0), state, start)
    chains = sampler.warmup(state, chains, 50)
    chains, (f, e) = sampler.run(state, chains, 100, observe=lambda s, x: (flux(x), s.energy(x) / L**2))
    start = chains.x
    print(f"T = {T:4}: mean flux factor {mc.estimate(f)}, energy per site {mc.estimate(e)}")
for name, phase in (("zero", 1), ("pi", -1)):
    best = min(uniform_flux(phase, b) for b in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
    print(f"ground state with flux {name}: {best:.5f}")

r"""Trace the fermions first, then sample them too: compact QED with two species on the 2x2 torus.

With one determinant per species the fermions are Gaussian at fixed links, and Wick's theorem gives their energy. Such
a state misses the correlations between the species. The second part samples links and occupations together and
multiplies the same wavefunction by a neural network of the occupations and of the closed loops. This factor is
gauge invariant, so Gauss's law stays exact.

    python examples/links_and_fermions.py --g2 1.0        # about two minutes on a GPU
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import optax

import mcgaussianx as mc
from mcgaussianx.gauge import GaugeLattice, GaugeMatter, KogutSusskind

parser = argparse.ArgumentParser()
parser.add_argument("--g2", type=float, default=1.0, choices=(0.3, 1.0))
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
jax.config.update("jax_enable_x64", True)

EXACT = {0.3: -16.599, 1.0: -14.450}  # exact diagonalization, see benchmarks/compact_qed
CHAINS, WIDTH, PERIOD = 1024, 32, 2 * np.pi
lattice = GaugeLattice((2, 2))
odd, even = (tuple(int(x) for x in np.flatnonzero(lattice.signs == s)) for s in (-1, 1))
H = KogutSusskind(lattice, *map(jnp.asarray, (args.g2, -1.0, 1.0, 0.0)), jnp.zeros(2))
terms = H.sampled()
key, network_key, x_key = jax.random.split(jax.random.key(args.seed), 3)


def moves_of_links(on=None):
    return [
        mc.Block(mc.translate(period=PERIOD, single=True), on, repeat=2 * lattice.n_links),
        mc.Block(mc.shift(lattice.cuts, 1.0, period=PERIOD), on, repeat=4),
        mc.Block(mc.shift(lattice.flux_quanta, period=PERIOD), on, repeat=8),
    ]


def network(q, c):
    """Logarithm of a complex factor, from the occupations and the traces of the closed loops."""
    loops = lattice.plaquette_traces(c["link"]), lattice.line_traces(c["link"])
    inputs = jnp.concatenate((2.0 * c["fermion"] - 1, *(part for z in loops for part in (z.real, z.imag))))
    hidden = jnp.tanh(q["in"] @ inputs + q["bias"])
    hidden += jnp.tanh(q["hidden"] @ hidden + q["shift"])
    real, imag = q["out"] @ hidden
    return real + 1j * imag


def energy(state, c):
    return sum(term.local(state, c) for term in terms).real


# Fermions traced.
state = GaugeMatter(lattice, (odd, even), degree=6).state(hopping=1.0, flux=-0.4)
sampler = mc.Metropolis(moves_of_links())
chains = sampler.warmup(state, sampler.init(key, state, lattice.random(x_key, (CHAINS,))), 100)
for step, shift in ((0.1, 1e-2), (0.025, 1e-3)):
    state, chains, _ = mc.minimize(
        state, (H,), sampler, chains, optax.sgd(step), steps=150, draws=1, natural=True, shift=shift
    )
chains = sampler.warmup(state, chains, 100)
_, values = sampler.run(state, chains, 200, thin=2, observe=H.local)
print(f"fermions traced             {mc.estimate(values.real)}", flush=True)

# Fermions sampled, with the same parameters and a factor that starts close to one.
# The network has 20 inputs: 8 occupations, and 6 loops with real and imaginary parts.
sizes = {"in": (WIDTH, 20), "hidden": (WIDTH, WIDTH), "out": (2, WIDTH)}
q = {
    name: jax.random.normal(k, s) / np.sqrt(s[1])
    for k, (name, s) in zip(jax.random.split(network_key, 3), sizes.items())
}
q |= {"out": 1e-2 * q["out"], "bias": jnp.zeros(WIDTH), "shift": jnp.zeros(WIDTH)}
state = mc.sample_both(state, x="link", factor=network, params=q)
n = lattice.n_sites
pairs = np.unique(np.sort(lattice.links, axis=1), axis=0)
hops = mc.Block(mc.exchange(np.concatenate((pairs, pairs + n))), "fermion", repeat=8)
sampler = mc.Metropolis([*moves_of_links("link"), hops])
neel = jnp.asarray(np.isin(np.arange(2 * n), (*odd, *(n + np.array(even)))).astype(int))
occupations = jnp.tile(neel, (CHAINS, 1))
chains = sampler.warmup(state, sampler.init(key, state, {"link": chains.x, "fermion": occupations}), 100)
for step, shift, steps in ((0.02, 1e-2, 200), (0.02, 1e-3, 100), (0.005, 1e-3, 100)):
    state, chains, _ = mc.minimize(
        state, terms, sampler, chains, optax.sgd(step), steps=steps, draws=2, natural=True, shift=shift, clip=5.0
    )
# New chains from random links.
start = {"link": lattice.random(jax.random.fold_in(x_key, 1), (CHAINS,)), "fermion": occupations}
chains = sampler.warmup(state, sampler.init(jax.random.fold_in(key, 1), state, start), 300)
_, values = sampler.run(state, chains, 200, thin=2, observe=energy)
result = mc.estimate(values)
print(f"fermions sampled, factor    {result}   R-hat {result.rhat:.3f}")
print(f"exact                       {EXACT[args.g2]}")

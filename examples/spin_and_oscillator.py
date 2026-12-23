r"""A spin and an oscillator in one Markov chain: the ground state of the quantum Rabi model.

$H = b^\dagger b + g\,\sigma^z(b+b^\dagger) - \Delta\,\sigma^x$ with g = 0.8 and Delta = 0.5. The configuration is a
spin and a coordinate. The wavefunction of each spin direction is a sum of two Gaussians.

    python examples/spin_and_oscillator.py        # half a minute on a laptop
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from gaussianx.operator import local
from gaussianx.vqs.conditional import Amplitude

import mcgaussianx as mc

jax.config.update("jax_enable_x64", True)
G, DELTA = 0.8, 0.5


def flip_spin(coupling, c):
    """The configuration connected by sigma^x, and its matrix element."""
    return {"spin": -c["spin"][None], "x": c["x"][None]}, coupling


def log_psi(q, c):
    x, s = c["x"][0], c["spin"][0]
    near = -(q["width"][0] ** 2) * (x + s * q["shift"][0]) ** 2
    far = q["mix"] - q["width"][1] ** 2 * (x + s * q["shift"][1]) ** 2
    return jnp.logaddexp(near, far)


H = (
    local.Connected(jnp.array([-DELTA]), flip_spin),
    local.Kinetic(jnp.ones(1), lambda c, e: {**c, "x": c["x"] + e}),
    local.Diagonal(lambda c, moments: c["x"][0] ** 2 / 4 - 0.5 + G * c["spin"][0] * c["x"][0]),
)
state = Amplitude({"width": jnp.full(2, 0.5), "shift": jnp.array([1.0, -0.5]), "mix": jnp.asarray(-1.0)}, log_psi)
sampler = mc.Metropolis([mc.Block(mc.flip(), "spin"), mc.Block(mc.translate(), "x", repeat=2)])
start = {"spin": jnp.ones((512, 1)), "x": jnp.zeros((512, 1))}
chains = sampler.warmup(state, sampler.init(jax.random.key(0), state, start), 200)
state, chains, history = mc.minimize(
    state, H, sampler, chains, optax.sgd(0.2), steps=200, draws=4, thin=2, natural=True
)


def energy(state, x):
    return local.local_value(H, state, jax.tree.map(lambda v: v[None], x))[0].real


_, samples = sampler.run(state, chains, 500, observe=energy)

b = np.diag(np.sqrt(np.arange(1, 60)), 1)
dense = np.kron(np.eye(2), b.T @ b) + G * np.kron(np.diag([1, -1]), b + b.T)
dense -= DELTA * np.kron([[0, 1], [1, 0]], np.eye(60))
print(f"energy {mc.estimate(samples)}, exact {np.linalg.eigvalsh(dense)[0]:.5f}")

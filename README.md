# mcgaussianx

Monte Carlo in JAX for fermions, bosons, spins, gauge fields and mixtures of them. One part of a system is sampled; the part that is Gaussian for a given sample is integrated out exactly by Wick's theorem.

| Package | Role |
|---|---|
| [gaussianx](https://github.com/LionSR/gaussianx) | Gaussian states, amplitudes, kernels, moments and local energies at a given configuration, exact samples |
| **mcgaussianx** | Markov chains, error estimates, optimizers, neural wavefunctions, an adapter to NetKet |
| [netketx](https://github.com/LionSR/FeedforwardTNS) | Tensor networks and Rényi entropies, from any $\ln\rho(x,y)$ |

mcgaussianx and netketx do not import each other. They meet at the function $\ln\rho(x,y)$, as in [`examples/renyi_with_netketx.py`](examples/renyi_with_netketx.py).

## Install

```sh
pip install "mcgaussianx @ git+https://github.com/LionSR/mcgaussianx"
pip install "mcgaussianx[netket] @ git+https://github.com/LionSR/mcgaussianx"   # with NetKet
```

Python 3.13 or newer. For GPUs install the matching [JAX build](https://docs.jax.dev/en/latest/installation.html).

## Fermions in a fluctuating field

Electrons on a ring share an interaction with immobile ions. The electrons are traced exactly for every ion configuration, so the chain runs over the ions alone and has no sign problem.

```python
import jax, jax.numpy as jnp, numpy as np
import mcgaussianx as mc

N, U, T = 16, 4.0, 0.2
K = -(jnp.eye(N, k=1) + jnp.eye(N, k=-1)).at[0, -1].set(1).at[-1, 0].set(1)

def hopping(U, w):
    return K + jnp.diag(U * w)

def ion_energy(U, w):
    return -U / 2 * jnp.sum(w)

def energy(state, w):
    return state.energy(w)

state = mc.ClassicalField(
    jnp.asarray(1 / T), jnp.asarray(U / 2), jnp.asarray(U), hopping, ion_energy,    # beta, mu, parameters
).with_contour(radius=2 + U / 2, tolerance=1e-5)        # bounds |level - mu| for every w

sampler = mc.Metropolis([mc.LocalSweep(mc.flip((0, 1)), sites=np.arange(N)[:, None])])
chains = sampler.init(jax.random.key(0), state, jax.random.bernoulli(jax.random.key(1), 0.5, (64, N)) * 1.0)
chains = sampler.warmup(state, chains, 200)
chains, values = sampler.run(state, chains, 1000, observe=energy)
print(mc.estimate(values))                              # mean and error, with .tau and .rhat
```

`hopping`, `ion_energy` and `energy` are part of the compiled program. Define them once, because a new `lambda` in a loop compiles again. `beta`, `mu` and the parameters are arrays and can change freely.

The same `ClassicalField` describes local moments (`mc.sphere`), U(1) links (`mc.translate(period=2 * np.pi)`) and Z2 links (`mc.flip()`), because `hopping` is any function that returns a Hermitian matrix.

## Mixtures

A configuration is an array or a dictionary of arrays, and every field has its own move:

```python
sampler = mc.Metropolis([
    mc.Block(mc.flip(), on="spin", repeat=4),
    mc.Block(mc.exchange(edges), on="fermion", repeat=8),
    mc.Block(mc.translate(), on="phonon"),
])
```

All blocks are accepted with the full weight. Step sizes are tuned in `warmup` and then stay fixed. `mc.Independent` replaces the chain when the state can be sampled exactly, as normalizing flows can.

`mc.minimize` optimizes ground states and, with a temperature, free energies. `natural=True` follows imaginary time projected on the variational manifold.

## Local updates without diagonalization

`LocalSweep` obtains the change of the fermion determinant from a contour integral of the Green's function and updates that function by low-rank matrices. A sweep over $N$ sites costs $O(N^3)$ instead of $O(N^4)$. `LocalSweep` leaves out one entry in eight at random, the other method none. Milliseconds per sweep and chain on an A100, in single precision with `delay=16` ([all timings](benchmarks/local_sweep/timing.csv)):

| Lattice | Chains | `LocalSweep` | one diagonalization per proposal |
|---|---|---|---|
| 8 × 8 | 64 | 0.09 | 0.66 |
| 8 × 8 | 512 | 0.06 | 0.28 |
| 12 × 12 | 64 | 0.36 | 7.51 |
| 12 × 12 | 512 | 0.27 | 4.82 |
| 16 × 16 | 64 | 0.99 | not measured |
| 16 × 16 | 512 | 0.84 | not measured |

`Chains.drift` is the rounding error accumulated by these updates. A `RuntimeWarning` appears if it is so large that the weights must have been wrong, for instance because a level left the contour.

## Examples and benchmarks

| Script | Content |
|---|---|
| [`examples/spin_and_oscillator.py`](examples/spin_and_oscillator.py) | Rabi model, spin and coordinate in one chain, against exact diagonalization |
| [`examples/gauge_links.py`](examples/gauge_links.py) | Z2 links coupled to fermions settle at flux π, as Lieb proved |
| [`examples/renyi_with_netketx.py`](examples/renyi_with_netketx.py) | Rényi entropies of a gaussianx state, sampled by netketx |
| [`benchmarks/`](benchmarks/README.md) | Comparisons with published results, and what is still open |

## Limits

- Fermions that are not Gaussian at fixed field, such as the repulsive Hubbard model, need a variational state. Their energies are upper bounds up to the statistical error.
- `LocalSweep` needs a bound on the spectrum that holds for every field.
- There is no replica exchange for `ClassicalField` yet. Close to a transition, start half of the chains ordered and half disordered and compare them by R-hat, as the Falicov-Kimball benchmark does.
- Chains can be split over several GPUs by sharding the leading axis of `x0`. Use a mesh with `AxisType.Auto`. This was tried on two simulated CPU devices, not on real GPUs.
- `NeuralGaussianPEPS` is experimental: optimizations from different seeds do not agree yet.
- There is no SU(2) gauge model yet, only the move for its links.

## Development

```sh
pip install -e ".[test]"
ruff check . && pytest -q
```

Apache License 2.0.

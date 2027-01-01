# mcgaussianx

Monte Carlo in JAX for fermions, bosons, spins, gauge fields and mixtures of them. One part of a system is sampled; the part that is Gaussian for a given sample is integrated out exactly by Wick's theorem. If no part is Gaussian, all parts are sampled together.

| Package | Role |
|---|---|
| [gaussianx](https://github.com/LionSR/gaussianx) | Gaussian states, amplitudes, kernels, moments and local energies at a given configuration, exact samples |
| **mcgaussianx** | Markov chains, error estimates, optimizers, neural wavefunctions, an adapter to NetKet |
| [netketx](https://github.com/LionSR/FeedforwardTNS) | Tensor networks and Rényi entropies, from any $\ln\rho(x,y)$ |

The contraction at a fixed configuration decides where a projected entangled-pair state (PEPS) belongs, not the physical space:

| State | Contraction at a fixed configuration | Library |
|---|---|---|
| Gaussian PEPS with fixed tensors | covariance matrix, exact | gaussianx |
| Gaussian tensors that depend on the configuration (neural Gaussian PEPS) | Pfaffian, exact | mcgaussianx |
| Spin states from fermionic partons with a projection | Pfaffian or determinant, exact | mcgaussianx |
| General tensors, fixed or neural, for spins, truncated bosons or fermions | boundary contraction, approximate on large lattices | netketx |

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

## Trace one part, or sample both

| At a fixed sample, the other part is | Use | Fermions, bosons or links are |
|---|---|---|
| Gaussian | `ClassicalField`, or a `Conditional` of gaussianx | traced by Wick's theorem |
| not Gaussian: it interacts, or a network correlates it | `sample_both(conditional, factor=..., backflow=...)` | sampled as a second field |
| without any Gaussian description | an `Amplitude` of gaussianx on a dictionary of fields | sampled, any number of fields |

`sample_both` keeps the parameters of the first state, so an optimization can start with the traced fermions and continue with the sampled ones:

```python
state = mc.sample_both(state, x="link", factor=network, params=q)     # configurations {"link": ..., "fermion": ...}
state, chains, history = mc.minimize(state, H.sampled(), sampler, chains, optax.sgd(0.02), steps=200, draws=2,
                                     natural=True, shift=1e-2, clip=5.0)
```

`factor` multiplies the wavefunction. `backflow` changes the Gaussian state itself with the whole configuration: the orbitals of the fermions, or the coordinates at which the Gaussian of the bosons is evaluated. For phonons the register is a `SqueezedTarget` of gaussianx, whose displacement and squeezing are any functions of the electron occupations. In the half-filled Holstein chain the analytic non-Gaussian states miss up to 1.9% of the energy, and a backflow of the phonon coordinates agrees with exact diagonalization within 0.003% on 4 and 6 sites ([`benchmarks/holstein`](benchmarks/holstein/)).

`mc.hopping` moves sampled fermions with amplitudes that depend on the other fields, such as a Peierls phase or a phonon coordinate. Without a factor or a backflow both forms give the same energy, and the traced one has less noise.

For gauge theories `GaugeBackflow` is such a network. It lets the orbitals depend on the occupations of all sites and on closed loops, for U(1), SU(2) and SU(3), and keeps Gauss's law exact:

```python
state = GaugeBackflow(matter).state(state)                            # starts equal to the traced state
```

[`examples/links_and_fermions.py`](examples/links_and_fermions.py) does this for compact QED with two species on the 2×2 torus. Energies of two seeds, from runs of the script whose output is not stored here:

| $g^2$ | fermions traced | fermions sampled, with backflow | exact |
|---|---|---|---|
| 0.3 | −16.183(2), −16.180(2) | −16.5967(7), −16.5949(15) | −16.599 |
| 1 | −13.684(4), −13.686(4) | −14.4486(2), −14.4487(2) | −14.450 |

## U(1), SU(2) and SU(3) gauge fields with fermions

`mcgaussianx.gauge` has lattice gauge theory in two or more dimensions with staggered fermions of any number of species. The links are not truncated, and there is no sign problem at any filling.

```python
import optax
from mcgaussianx.gauge import GaugeLattice, GaugeMatter, KogutSusskind

lattice = GaugeLattice((4, 4))
odd = tuple(int(x) for x in np.flatnonzero(lattice.signs < 0))    # occupied at strong coupling
H = KogutSusskind(lattice, g2=jnp.asarray(1.0), magnetic=jnp.asarray(1.0), t=jnp.asarray(1.0),
                  mass=jnp.asarray(0.0), mu=jnp.zeros(1))
state = GaugeMatter(lattice, occupied=(odd,), degree=4).state()

sampler = mc.Metropolis([
    mc.Block(mc.translate(period=2 * np.pi, single=True), repeat=4 * lattice.n_links),
    mc.Block(mc.shift(lattice.cuts, 1.0, period=2 * np.pi), repeat=4),    # closed lines around the torus
    mc.Block(mc.shift(lattice.flux_quanta, period=2 * np.pi), repeat=8),  # sectors of the total flux
])
theta = lattice.random(jax.random.key(1), (64,))
chains = sampler.warmup(state, sampler.init(jax.random.key(0), state, theta), 100)
state, chains, history = mc.minimize(state, (H,), sampler, chains, optax.sgd(0.05), steps=100, draws=2,
                                     natural=True, shift=1e-2)
```

The length of the shape is the number of dimensions: `GaugeLattice((4, 4, 4))` is a cubic lattice, and all states and operators work on it. For SU(2) with two colors, use `GaugeLattice((4, 4), group=SU2())`. The links are then unit quaternions, and the sampler has one block of `mc.sphere(1.0)` and one of `mc.reflect(lattice.cuts)`, which changes the sign of closed lines around the torus.

The weight of the links does not contain the fermions, so sweeps are cheap: move one link at a time and repeat often. Moves of all links at once lag behind the optimization, and the energy then diverges. `chunk` in `mc.minimize` bounds the memory on larger lattices.

The orbitals are a polynomial of the covariant hopping matrix applied to the strong-coupling state. Gauss's law therefore holds exactly, and no matrix is diagonalized. The states are close to those of [arXiv:2304.05916](https://arxiv.org/abs/2304.05916), with rotation angles that depend on the energy of a level instead of one parameter per pair of levels. `H.densities` returns the energy by terms.

`GaugeMatter(..., canted=True)` puts two species into one determinant that mixes them, for different chemical potentials. It fixes only the mean of $N_1-N_2$. In compact QED at finite density its energy is lower than that of our two determinants with fixed numbers ([`benchmarks/compact_qed`](benchmarks/compact_qed/)).

`GaugeMatter(..., backflow=Smearing(), dressing=Smearing())` replaces the links by a gauge-equivariant network of the links, in the hopping matrix of the fermions and in the loops of $\Psi_G$. Such networks come from the sampling of lattice actions. Gauss's law stays exact. Any class with the two methods of `mcgaussianx.gauge.LinkMap` works, if it is smooth in the links.

`GaussianPEPS(lattice, copies)` is a gauged Gaussian PEPS of the links: virtual fermions in a Gaussian state, contracted exactly by one determinant. `GaussianPEPSSweep` moves its links with low-rank updates. To optimize it, or any other wavefunction of continuous fields, with the drivers of NetKet, use `field_state`:

```python
import netket as nk
from mcgaussianx.netket import field_state

ket, energy = field_state(state, H, sampler, chains.x, n_samples=1024, n_discard_per_chain=0, chunk_size=64)
nk.driver.VMC_SR(energy, optax.sgd(0.02), diag_shift=1e-3, variational_state=ket).run(200)
```

The step in imaginary time is twice the learning rate, and `diag_shift` is an absolute number, while `shift` of `mc.minimize` is relative to the mean eigenvalue of the metric. On a computer with one GPU, set `NETKET_SHARDING=0`: NetKet otherwise evaluates the energy inside `jax.shard_map`, where the fast kernels for determinants do not run.

## Local updates without diagonalization

`LocalSweep` obtains the change of the fermion determinant from a contour integral of the Green's function and updates that function by low-rank matrices. A sweep over $N$ sites costs $O(N^3)$ instead of $O(N^4)$. [`benchmarks/local_sweep/timing.py`](benchmarks/local_sweep/timing.py) compares it with one diagonalization per proposal. Milliseconds per sweep and chain on one A100 for 64 / 256 chains, with eight sweeps per matrix inversion:

| Lattice | Precision | `LocalSweep` | one diagonalization per proposal |
|---|---|---|---|
| 8×8 | single | 0.17 / 0.07 | 1.05 / 0.40 |
| 8×8 | double | 0.20 / 0.10 | 1.19 / 0.54 |
| 12×12 | single | 0.38 / 0.26 | 7.8 / 5.4 |
| 12×12 | double | 0.55 / 0.44 | 22 / 11 |
| 16×16 | single | 0.76 / 0.61 | not run |
| 16×16 | double | 1.26 / 1.15 | not run |

`Chains.drift` is the rounding error of the logarithm of the weight that these updates accumulate. After the 64 sweeps of this comparison it is at most 1.5·10⁻³ in single and 2.4·10⁻⁵ in double precision. A `RuntimeWarning` appears if it is so large that the weights must have been wrong, for instance because a level left the contour.

## Examples and benchmarks

| Script | Content |
|---|---|
| [`examples/spin_and_oscillator.py`](examples/spin_and_oscillator.py) | Rabi model, spin and coordinate in one chain, against exact diagonalization |
| [`examples/links_and_fermions.py`](examples/links_and_fermions.py) | Compact QED with the fermions traced, then sampled with a neural backflow, against exact diagonalization |
| [`examples/gauge_links.py`](examples/gauge_links.py) | Z2 links coupled to fermions settle at flux π, as Lieb proved |
| [`examples/renyi_with_netketx.py`](examples/renyi_with_netketx.py) | Rényi entropies of a gaussianx state, sampled by netketx |
| [`benchmarks/`](benchmarks/README.md) | Comparisons with published results, and what is still open |

## Limits

- Fermions that are not Gaussian at fixed field, such as the repulsive Hubbard model, need a variational state. Their energies are upper bounds up to the statistical error.
- `LocalSweep` needs a bound on the spectrum that holds for every field.
- There is no replica exchange for `ClassicalField` yet. Close to a transition, start half of the chains ordered and half disordered and compare them by R-hat, as the Falicov-Kimball benchmark does.
- If JAX sees several GPUs on one node, the chains and samples are divided equally among them. The number of chains must be a multiple of the number of GPUs, otherwise one GPU does everything. A step of the SU(3) minimization on 8×8 with 256 samples takes 16.1 s on one A100 and 4.8 s on four. Several nodes were not tried.
- `NeuralGaussianPEPS` is experimental: optimizations from different seeds do not agree yet.
- Two species of fermions that start from a Néel state miss its spin fluctuations. At strong coupling their energy is far above the exact one. `sample_both` with a factor can add them; this was tried on 2×2 only.
- The SU(2) code is checked on one link, one plaquette without fermions, for gauge invariance, and against second-order perturbation theory at strong coupling. At intermediate coupling there is no exact reference with fermions, and the total energies of a published calculation differ from ours ([`benchmarks/su2_matter`](benchmarks/su2_matter/)).
- `Smearing` networks can create a second maximum of the weight of the links that continued chains never visit. Start new chains at random configurations before trusting an energy, and compare R-hat. At weak coupling for SU(2) this test still fails.

- `sample_both` needs a pure control, fermions in a Slater determinant or a paired state, and moves that conserve every particle number. Mixed states and traced bosons cannot be converted yet.

## Development

```sh
pip install -e ".[test]"
ruff check . && pytest -q
```

Apache License 2.0.

"""Neural Gaussian PEPS for the periodic Hubbard model at U/t = 8, arXiv:2611.26604.

A residual convolutional network maps the occupations to the pairing matrix of every site.
The paper reports the 16 x 4 lattice; the default 4 x 4 lattice and the `square` grid are not from it.
By default the energies are not projected on lattice symmetries, unlike those of Table G1; the options
`rotation`, `reflections` and `spin_flip` of `Point` add a projection.

    python reproduce_2611_26604.py --grid test
    python reproduce_2611_26604.py --grid square --shard 0 2
"""

from pathlib import Path
from time import perf_counter
from typing import Literal

import flax.linen as nn
import gaussianx as ng
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax
from gaussianx import experiment as ex

from mcgaussianx import models, netket


class Point(ex.Config):
    """One optimization, followed by an evaluation on fresh Markov chains."""

    shape: tuple[int, int] = (4, 4)
    down: int = 7
    up: int = 7
    U: float = 8.0
    n_virtual: int = 2
    blocks: int = 4
    last_scale: float = 0.1
    """Factor on the last convolution of every residual block at initialization."""
    head_scale: float = 1.0
    """Factor on the weights of the affine head at initialization. Zero gives a Gaussian state, fixed by the biases."""
    head_bias: float = 0.0
    """Standard deviation of the biases of the affine head at initialization, zero in the paper."""
    start_beta: float = 0.0
    """If positive, the biases of the affine head start from the Gaussian state of free electrons with pair
    amplitudes exp(-start_beta * band energy / 2), instead of the biases set by `head_bias`. This is not in
    the paper."""
    start_d: float = 0.0
    """Multiplies these pair amplitudes by 1 + start_d (cos kx - cos ky), which mixes in d-wave pairs."""
    rotation: int = 0
    """Eigenvalue 1 or -1 of the rotation by 90 degrees on which the state is projected; 0 for no projection."""
    reflections: tuple[int, int] = (0, 0)
    """The same for the reflections x -> -x and y -> -y."""
    spin_flip: int = 0
    """The same for the exchange of the two spins, which needs equal numbers. A singlet of 2 n electrons has (-1)^n."""
    steps: int = 1000
    samples: int = 2048
    """Also the number of Markov chains, which persist through the optimization."""
    sweeps: int = 16
    """Proposals per site between two optimization steps, as in the 4 x 4 example of the authors' code."""
    thermal: int = 4096
    """Proposals per chain before the first optimization step, as in the authors' code."""
    rate: float = 1.0
    """Learning rate. At this value `step_norm` limits almost every update, as in the paper."""
    step_norm: float = 0.5
    """Largest Euclidean norm of a parameter update, C0 in Eq. (D1)."""
    decay_start: int = 1000
    decay_scale: float = 1500.0
    shift: float = 1e-3
    """Regularization in units of the mean eigenvalue of the metric. The paper stops an iterative solver instead."""
    decay: tuple[float, float] = (0.95, 0.995)
    clip: float = 5.0
    """Bound on the local energies in the gradient, in standard deviations."""
    delay: int = 1
    """Delay slots of the contraction. With one slot every region pairs all of its closed modes. The paper uses
    a pivot threshold and 16 to 20 slots on 16 x 4."""
    renew_every: int = 0
    """Steps between two renewals of some chains at random configurations; 0 keeps all chains."""
    renew_share: float = 0.1
    chunk: int = 2048
    """Configurations contracted together. A quarter of this number is differentiated together."""
    seed: int = 0
    validation: int = 2**16


class Options(ex.Config):
    grid: Literal["test", "pilot", "square", "strip"] = "test"
    shard: tuple[int, int] = (0, 1)
    root: Path = ex.data_root("neural-gaussian-peps")
    output: Path | None = None
    """Write the finished points of the grid to this CSV file."""


class ResidualCNN(nn.Module):
    """Appendix B: occupation embedding, pre-activation residual blocks and an affine head."""

    shape: tuple[int, int]
    n_virtual: int
    blocks: int
    last_scale: float
    head_scale: float = 1.0
    head_bias: float = 0.0
    start: tuple[float, ...] | None = None

    @nn.compact
    def __call__(self, x):
        m = 2 + 4 * self.n_virtual
        width = m * (m - 1) // 2
        down, up = jnp.split(x.astype(jnp.int32).reshape(-1, 2, *self.shape), 2, axis=1)
        # In single precision the Cholesky factorization of stochastic reconfiguration fails.
        f64 = {"param_dtype": jnp.float64, "dtype": jnp.float64}
        y = nn.Embed(4, width, embedding_init=nn.initializers.normal(1.0), **f64)((down + 2 * up)[:, 0])

        def convolve(z, **options):
            """Periodic 3 x 3 convolution as a dense layer on the shifted copies, for GPUs without cuDNN support."""
            shifts = [jnp.roll(z, (i, j), (1, 2)) for i in (-1, 0, 1) for j in (-1, 0, 1)]
            return nn.Dense(width, **options, **f64)(jnp.concatenate(shifts, -1))

        scaled = nn.initializers.variance_scaling(self.last_scale**2, "fan_in", "truncated_normal")
        for _ in range(self.blocks):
            z = y / jnp.sqrt(jnp.mean(y**2, axis=(1, 2, 3), keepdims=True) + 1e-6)
            z = convolve(nn.gelu(z))
            y = y + convolve(nn.gelu(z), kernel_init=scaled)
        head = nn.initializers.variance_scaling(self.head_scale**2, "fan_in", "truncated_normal")
        bias = nn.initializers.normal(self.head_bias)
        if self.start is not None:
            bias = lambda key, shape, dtype: jnp.asarray(self.start, dtype)
        y = nn.Dense(width, kernel_init=head, bias_init=bias, **f64)(y / (self.blocks + 1) ** 0.5)
        return y.reshape(len(y), -1, width)


def free_tensor(p: Point) -> tuple[float, ...]:
    r"""Entries of the site tensor whose pair amplitudes are $e^{-\beta\epsilon_k/2}$ for `start_beta`.

    Two virtual modes per bond suffice for a good fit; further modes start decoupled.
    """
    used = 2
    if p.n_virtual < used:
        raise ValueError("`start_beta` needs at least two virtual modes per bond")
    m = 2 + 4 * used
    i, j = np.triu_indices(m, 1)
    k = np.stack([g.ravel() for g in np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in p.shape), indexing="ij")])
    target = jnp.exp(p.start_beta * jnp.sum(jnp.cos(k), axis=0)) * (1 + p.start_d * (jnp.cos(k[0]) - jnp.cos(k[1])))
    bonds = np.zeros((k.shape[1], 4 * used, 4 * used), complex)
    for axis in range(2):
        low, high = (np.arange(used) + leg * used for leg in (2 * axis, 2 * axis + 1))
        bonds[:, high, low] = np.exp(1j * k[axis])[:, None]
        bonds[:, low, high] = -np.exp(-1j * k[axis])[:, None]

    def loss(entries):
        Z = jnp.zeros((m, m)).at[i, j].set(entries)
        Z = Z - Z.T
        inner = jnp.broadcast_to(Z[2:, :2], (len(bonds), 4 * used, 2)).astype(complex)
        pairs = Z[:2, :2] - Z[:2, 2:] @ jnp.linalg.solve(Z[2:, 2:] + bonds, inner)
        wanted = target[:, None, None] * jnp.array([[0, 1], [-1, 0]])
        return jnp.mean(jnp.abs(pairs - wanted) ** 2)

    optimizer = optax.lbfgs()

    def fit(entries):
        def step(carry, _):
            entries, memory = carry
            value, slope = optax.value_and_grad_from_state(loss)(entries, state=memory)
            update, memory = optimizer.update(slope, memory, entries, value=value, grad=slope, value_fn=loss)
            return (optax.apply_updates(entries, update), memory), None

        entries = jax.lax.scan(step, (entries, optimizer.init(entries)), length=600)[0][0]
        return entries, loss(entries)

    starts = 0.3 * jax.random.normal(jax.random.key(0), (12, len(i)))
    fits, losses = jax.jit(jax.vmap(fit))(starts.at[:, 0].add(1.0))
    best = int(jnp.nanargmin(losses))
    size = 2 + 4 * p.n_virtual
    at = np.concatenate([[0, 1], *(2 + leg * p.n_virtual + np.arange(used) for leg in range(4))])
    Z = np.zeros((size, size))
    Z[at[i], at[j]] = fits[best]
    return tuple(Z[np.triu_indices(size, 1)].tolist())


def symmetries(p: Point) -> list[tuple[np.ndarray, int]]:
    """Permutations of the orbitals, down before up, with the eigenvalues that the state shall have."""
    n = p.shape[0] * p.shape[1]
    x, y = np.divmod(np.arange(n), p.shape[1])

    def lattice(x, y):
        site = x % p.shape[0] * p.shape[1] + y % p.shape[1]
        return np.concatenate([site, site + n])

    if p.rotation and p.shape[0] != p.shape[1]:
        raise ValueError("a rotation by 90 degrees needs a square lattice")
    pairs = [
        (lattice(-y, x), p.rotation),
        (lattice(-x, y), p.reflections[0]),
        (lattice(x, -y), p.reflections[1]),
        (np.roll(np.arange(2 * n), n), p.spin_flip),
    ]
    return [(g, value) for g, value in pairs if value]


def bounded(p: Point) -> optax.GradientTransformation:
    """Gradient steps with the bound of Eq. (D1) on their norm, which decreases after `decay_start`."""

    def update(grads, count, params=None):
        bound = p.step_norm / (1 + jnp.maximum(count - p.decay_start, 0) / p.decay_scale)
        scale = p.rate * bound / jnp.maximum(bound, p.rate * optax.global_norm(grads))
        return jax.tree.map(lambda g: -scale * g, grads), count + 1

    return optax.GradientTransformation(lambda params: jnp.zeros((), jnp.int32), update)


def compute(p: Point, run: ex.Run):
    clock = perf_counter()
    # Skips connected configurations without a matrix element.
    nk.config.netket_experimental_packed_kernel = True
    H = ng.operator.Hubbard.square(p.shape, U=p.U)
    hilbert = netket.fermions(p.shape[0] * p.shape[1], p.down, p.up)
    h = netket.to_netket(H, hilbert)
    edges = [(int(i), int(j)) for i, j in np.argwhere(np.triu(np.asarray(H.hopping), 1))]
    sampler = netket.lattice_sampler(
        p.shape[0] * p.shape[1], p.down, p.up, edges, n_chains=p.samples,
        sweep_size=p.sweeps * p.shape[0] * p.shape[1],
    )
    network = ResidualCNN(
        p.shape, p.n_virtual, p.blocks, p.last_scale, p.head_scale, p.head_bias,
        free_tensor(p) if p.start_beta else None,
    )
    model = models.NeuralGaussianPEPS.square(p.shape, p.n_virtual, network, delay=p.delay)
    chunk = p.chunk
    if sector := symmetries(p):
        model = models.SymmetryProjected.from_generators(model, sector)
        chunk = max(1, chunk // len(model.characters))
    state = nk.vqs.MCState(
        sampler, model, n_samples=p.samples,
        n_discard_per_chain=0, chunk_size=min(chunk, p.samples), seed=p.seed, sampler_seed=p.seed + 1,
    )
    driver = netket.adaptive_sr(
        h, bounded(p), clip=p.clip, shift=p.shift, decay=p.decay, variational_state=state,
        chunk_size_bwd=min(max(1, chunk // 4), p.samples),
    )
    if p.thermal:
        state.sample(n_discard_per_chain=-(-p.thermal // sampler.sweep_size))
    log = nk.logging.RuntimeLog()
    setup, clock = perf_counter() - clock, perf_counter()
    callbacks = [netket.stop_outside_spectrum(H, p.down, p.up)]
    if p.renew_every:
        callbacks.append(netket.renew_chains(every=p.renew_every, share=p.renew_share, seed=p.seed + 2))
    driver.run(p.steps, out=log, show_progress=False, callback=callbacks)
    training, clock = perf_counter() - clock, perf_counter()

    fresh = netket.independent_state(
        state, n_samples=p.validation, n_discard_per_chain=20, chunk_size=min(chunk, p.samples), seed=p.seed + 101
    )
    metrics = {
        **netket.summary(fresh, h), "parameters": int(state.n_parameters), "setup_seconds": setup,
        "training_seconds": training, "validation_seconds": perf_counter() - clock,
        "device": jax.devices()[0].device_kind,
    }
    history = log.data["Energy"]
    arrays = {"energy": np.real(np.asarray(history["Mean"])), "variance": np.asarray(history["Variance"])}
    run.save_state(state.parameters, "parameters.eqx")
    return metrics, arrays


def grid(name: str) -> list[Point]:
    if name == "test":
        return [
            Point(shape=(2, 3), down=2, up=2, n_virtual=1, blocks=1, steps=60, samples=256, validation=2**12)
        ]
    if name == "pilot":
        return [Point(steps=60, validation=2**13), Point(shape=(16, 4), down=28, up=28, steps=8, validation=2**11)]
    if name == "square":
        return [Point(n_virtual=v, steps=2000, seed=s) for v in (2, 3) for s in range(3)]
    return [Point(shape=(16, 4), down=28, up=28, n_virtual=v, blocks=b) for v, b in ((2, 4), (2, 8), (3, 4))]


def main(options: Options) -> None:
    with jax.enable_x64():
        runs = ex.sweep(grid(options.grid), compute, shard=options.shard, root=options.root)
    rows = ex.records(runs)
    for row in rows:
        print({k: v for k, v in row.items() if not k.startswith("_")})
    if options.output is not None:
        ex.write_rows(options.output, rows)


if __name__ == "__main__":
    ex.run_cli(Options, main)

"""Neural Gaussian PEPS for the periodic Hubbard model at U/t = 8, arXiv:2611.26604.

A residual convolutional network maps the occupations to the pairing matrix of every site.
The energies are not projected on lattice symmetries, unlike those of Table G1.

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
    steps: int = 1000
    samples: int = 2048
    """Also the number of Markov chains, which persist through the optimization."""
    sweeps: int = 4
    """Proposals per site between two optimization steps."""
    rate: float = 0.01
    """Learning rate, equal to half the imaginary-time step. It must stay well below the inverse width of
    the energy spectrum, which is about 0.01 here; the paper states only the bound on the update."""
    step_norm: float = 0.5
    """Largest Euclidean norm of a parameter update, C0 in Eq. (D1)."""
    decay_start: int = 1000
    decay_scale: float = 1500.0
    diag_shift: float = 1e-3
    momentum: float = 0.95
    clip: float = 5.0
    """Bound on the local energies in the gradient, in standard deviations."""
    delay: int = 8
    """Delay slots of the contraction. The paper uses 16 to 20 on 16 x 4; more slots cost time on every step."""
    renew_every: int = 10
    """Steps between two renewals of some chains at random configurations; 0 keeps all chains."""
    renew_share: float = 0.1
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
        y = nn.Dense(width, **f64)(y / (self.blocks + 1) ** 0.5)
        return y.reshape(len(y), -1, width)


def bounded(p: Point) -> optax.GradientTransformation:
    """Gradient steps with the bound of Eq. (D1) on their norm, which decreases after `decay_start`."""

    def update(grads, count, params=None):
        bound = p.step_norm / (1 + jnp.maximum(count - p.decay_start, 0) / p.decay_scale)
        scale = p.rate * bound / jnp.maximum(bound, p.rate * optax.global_norm(grads))
        return jax.tree.map(lambda g: -scale * g, grads), count + 1

    return optax.GradientTransformation(lambda params: jnp.zeros((), jnp.int32), update)


def compute(p: Point, run: ex.Run):
    clock = perf_counter()
    H = ng.operator.Hubbard.square(p.shape, U=p.U)
    hilbert = netket.fermions(p.shape[0] * p.shape[1], p.down, p.up)
    h = netket.to_netket(H, hilbert)
    edges = [(int(i), int(j)) for i, j in np.argwhere(np.triu(np.asarray(H.hopping), 1))]
    sampler = netket.lattice_sampler(
        p.shape[0] * p.shape[1], p.down, p.up, edges, n_chains=p.samples,
        sweep_size=p.sweeps * p.shape[0] * p.shape[1],
    )
    network = ResidualCNN(p.shape, p.n_virtual, p.blocks, p.last_scale)
    state = nk.vqs.MCState(
        sampler, models.NeuralGaussianPEPS.square(p.shape, p.n_virtual, network, delay=p.delay), n_samples=p.samples,
        n_discard_per_chain=0, chunk_size=min(2048, p.samples), seed=p.seed, sampler_seed=p.seed + 1,
    )
    driver = netket.clipped_sr(
        h, bounded(p), clip=p.clip, diag_shift=p.diag_shift, momentum=p.momentum, variational_state=state, mode="real",
    )
    log = nk.logging.RuntimeLog()
    setup, clock = perf_counter() - clock, perf_counter()
    callbacks = [netket.stop_outside_spectrum(H, p.down, p.up)]
    if p.renew_every:
        callbacks.append(netket.renew_chains(every=p.renew_every, share=p.renew_share, seed=p.seed + 2))
    driver.run(p.steps, out=log, show_progress=False, callback=callbacks)
    training, clock = perf_counter() - clock, perf_counter()

    fresh = netket.independent_state(
        state, n_samples=p.validation, n_discard_per_chain=20, chunk_size=min(2048, p.samples), seed=p.seed + 101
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

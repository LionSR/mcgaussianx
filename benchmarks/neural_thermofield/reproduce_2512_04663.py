"""Doped Hubbard model at finite temperature with a purified neural state, arXiv:2512.04663, Fig. 1(C).

The state starts from free fermions at a small inverse temperature `beta0`. The work operator
H x 1 - 1 x H0 turns it into the interacting state at `beta0` (Eqs. 10, 11), and H alone cools
it further. Each step projects imaginary time on the manifold (`mcgaussianx.imaginary_time_step`). The paper fits
each step by fidelity instead, and multiplies the determinant by a Jastrow factor, absent here.

    python reproduce_2512_04663.py --grid test       # four sites with an exact reference
    python reproduce_2512_04663.py --grid square --shard 0 6
"""

from pathlib import Path
from time import perf_counter
from typing import Literal

import flax.linen as nn
import gaussianx as ng
import jax
import jax.numpy as jnp
import numpy as np
from gaussianx import experiment as ex

import mcgaussianx as mc
from mcgaussianx import models, netket


class Point(ex.Config):
    """One cooling run; energies are recorded at every step."""

    shape: tuple[int, int] = (4, 4)
    down: int = 7
    up: int = 7
    U: float = 4.0
    beta0: float = 0.2
    beta: float = 4.0
    step: float = 0.01
    """Step in the inverse temperature."""
    channels: int = 16
    samples: int = 16384
    power: float = 1.5
    """The samples follow |psi|**power; the paper calls this umbrella sampling (Eq. H15).
    A power near 1 leaves few effective samples on larger lattices."""
    diag_shift: float = 1e-6
    momentum: float = 0.99
    """Share of the previous velocity, beyond its known drift, in the guess for the next step."""
    seed: int = 0


class Options(ex.Config):
    grid: Literal["test", "sampling", "square", "convergence"] = "test"
    shard: tuple[int, int] = (0, 1)
    root: Path = ex.data_root("neural-thermofield")
    output: Path | None = None
    """Write the cooling curves of the finished points to this CSV file."""


class PairOrbitals(nn.Module):
    """Change of the pair orbitals, from two hidden layers that read both layers of both spins.

    The weights depend on displacements only, so that translating the electrons translates the pair orbitals.
    """

    channels: int
    shape: tuple[int, int]

    @nn.compact
    def __call__(self, x):
        n = self.shape[0] * self.shape[1]
        # displacement[i, j] is the site at r_j - r_i.
        displacement = ng.lattice.translation_perms(ng.lattice.Lattice.rectangular(self.shape, pbc=True))
        normal = nn.initializers.normal

        def linear(name, y, features, scale):
            weights = self.param(name, normal(scale), (n, y.shape[-1], features), jnp.float64)
            return jnp.einsum("bjc,ijcf->bif", y, weights[displacement])

        y = jnp.moveaxis((2.0 * x - 1.0).reshape(-1, 4, n), 1, 2)  # batch, site, spin and layer
        for i in range(2):
            bias = self.param(f"bias_{i}", normal(0.3), (self.channels,), jnp.float64)
            y = jnp.tanh(linear(f"weights_{i}", y, self.channels, (n * y.shape[-1]) ** -0.5) + bias)
        y = linear("orbitals", y, 2 * n, 1e-3).reshape(-1, n, 2, n)  # batch, site, spin, displacement
        # Pair (i, j) takes the output of site i at the displacement from i to j.
        return jnp.take_along_axis(jnp.moveaxis(y, 2, 1), displacement[None, None], axis=-1).reshape(len(x), -1)


def two_layers(physical, auxiliary, U: float):
    """Hopping matrices of the two layers, and the interaction on the physical one."""
    zero = jnp.zeros_like(physical)
    n = len(physical)
    return ng.operator.Hubbard(
        jnp.block([[physical, zero], [zero, auxiliary]]), jnp.concatenate((jnp.full(n, U), jnp.zeros(n)))
    )


def exact(p: Point, betas):
    """Canonical energies from the full spectrum, for systems small enough to diagonalize."""
    space = netket.fermions(p.shape[0] * p.shape[1], p.down, p.up)
    if space.n_states > 4000:
        return np.full(len(betas), np.nan)
    w = np.linalg.eigvalsh(netket.to_netket(ng.operator.Hubbard.square(p.shape, U=p.U), space).to_dense())
    weights = np.exp(-np.asarray(betas)[:, None] * (w - w[0]))
    return weights @ w / weights.sum(1)


def compute(p: Point, run: ex.Run):
    n = p.shape[0] * p.shape[1]
    H = ng.operator.Hubbard.square(p.shape, U=p.U)
    h = jnp.real(H.hopping)
    energies, V = jnp.linalg.eigh(h)
    phi = (V * jnp.exp(-p.beta0 * energies / 2)) @ V.T
    edges = np.argwhere(np.triu(np.asarray(h), 1))
    sampler = netket.thermofield_sampler(
        n, p.down, p.up, edges, n_chains=p.samples, sweep_size=4 * n, machine_pow=p.power
    )
    model = models.NeuralThermofield(jnp.stack((phi, phi)), PairOrbitals(p.channels, p.shape))
    params = model.init(jax.random.key(p.seed), jnp.zeros((1, 4 * n)))["params"]
    n_parameters = sum(v.size for v in jax.tree.leaves(params))
    physical = netket.to_netket(two_layers(h, 0 * h, p.U), sampler.hilbert)
    work = netket.to_netket(two_layers(h, -h, p.U), sampler.hilbert)

    clock = perf_counter()
    chains = sampler.init_state(model, {"params": params}, p.seed + 1)
    chains = sampler.reset(model, {"params": params}, chains)
    _, chains = sampler.sample(model, {"params": params}, state=chains, chain_length=50)
    switching = round(p.beta0 / p.step)
    rows = []
    known = velocity = jax.tree.map(jnp.zeros_like, params)
    for i in range(round(p.beta / p.step) + 1):
        # The parameters changed, so the probabilities stored with the chains are stale.
        chains = sampler.reset(model, {"params": params}, chains)
        x, chains = sampler.sample(model, {"params": params}, state=chains, chain_length=2)
        # The estimate belongs to the state before the step.
        measured = params
        # Cooling acts on the pair orbitals as phi -> exp(-tau h) phi. The samples determine the rest.
        # At fixed temperature, in the switching stage, h acts on both layers and cancels.
        drift = jax.tree.map(jnp.zeros_like, params)
        if i >= switching:
            drift["pairs"] = -h @ params["pairs"]
        guess = jax.tree.map(lambda d, v, k: d + p.momentum * (v - k), drift, velocity, known)
        known = drift
        # Imaginary time is beta / 2.
        params, velocity, estimate = mc.imaginary_time_step(
            model, params, work if i < switching else physical, x[:, -1], p.step / 2,
            power=p.power, shift=p.diag_shift * n_parameters, chunk=512, guess=guess,
        )
        rows.append(jnp.stack((*estimate, chains.acceptance)))
    # The first rows belong to the switching stage and carry no temperature.
    energy, error, variance, effective, acceptance = np.asarray(jnp.stack(rows[switching:])).T
    betas = np.arange(switching, len(rows)) * p.step
    reference = exact(p, betas)
    arrays = {
        "beta": betas, "energy": energy, "error": error, "variance": variance, "effective_samples": effective,
        "acceptance": acceptance, "exact": reference,
    }
    run.save_state(measured, "parameters.eqx")
    metrics = {
        "final_energy": float(energy[-1]), "worst_deviation": float(np.max(np.abs(energy - reference))),
        "parameters": sum(v.size for v in jax.tree.leaves(params)), "seconds": perf_counter() - clock,
        "device": jax.devices()[0].device_kind,
    }
    return metrics, arrays


def grid(name: str) -> list[Point]:
    small = Point(shape=(4, 1), down=2, up=2, U=8.0, channels=8, samples=1024, step=0.02)
    if name == "test":
        return [ex.replace(small, beta=1.0)]
    if name == "sampling":
        return [ex.replace(small, power=a, samples=n, seed=s) for a in (1.0, 1.5, 2.0) for n in (1024, 4096, 16384) for s in range(3)]
    if name == "convergence":
        # The baseline is the U = 4 curve of the square grid.
        changes = (dict(channels=8), dict(channels=32), dict(samples=8192), dict(step=0.005))
        return [Point(**c, seed=s) for c in changes for s in range(2)]
    return [Point(U=U, seed=s) for U in (1.0, 2.0, 4.0) for s in range(6)]


def main(options: Options) -> None:
    with jax.enable_x64():
        runs = ex.sweep(grid(options.grid), compute, shard=options.shard, root=options.root)
    rows = []
    for run, record in zip(runs, ex.records(runs), strict=True):
        curves = run.load_arrays()
        config = {k: record[k] for k in ("down", "up", "U", "channels", "samples", "power", "step", "momentum", "seed")}
        columns = ["beta", "energy", "error", "variance", "effective_samples", "acceptance"]
        if np.isfinite(curves["exact"]).all():
            columns.append("exact")
        # Every multiple of 0.05 on the time grid, which covers the temperatures of the Lanczos reference there.
        picks = [i for i, b in enumerate(curves["beta"]) if abs(b / 0.05 - round(b / 0.05)) < 1e-6]
        rows += [{**config, **{k: float(curves[k][i]) for k in columns}} for i in picks]
    if options.output is None:
        for row in rows:
            print(row)
    else:
        ex.write_rows(options.output, rows)


if __name__ == "__main__":
    ex.run_cli(Options, main)

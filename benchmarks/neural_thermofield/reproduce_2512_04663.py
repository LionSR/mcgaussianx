"""Doped Hubbard model at finite temperature with a purified neural state, arXiv:2512.04663, Fig. 1(C).

    python reproduce_2512_04663.py --figures four_sites     # four sites, about a minute
    python reproduce_2512_04663.py --shard 0 6              # one sixth of the runs on 4 x 4 sites
    python reproduce_2512_04663.py --stage collect          # write the tables and draw

`README.md` explains the settings. Energies are in units of the hopping.
"""

from pathlib import Path

import flax.linen as nn
import gaussianx as ng
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gaussianx import ed
from gaussianx.experiment import Config, Run, SweepOptions, make_files, records, run_cli
from gaussianx.reference import Hubbard, Lattice, Problem, Sector

import mcgaussianx as mc
from mcgaussianx import models, netket

HERE = Path(__file__).parent
DATA = HERE / "data"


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


class Cooling(Config):
    """One cooling run from the inverse temperature `beta0` to `beta`, with the energy at every step."""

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

    def compute(self, run: Run) -> tuple[dict, dict]:
        """Turn free electrons at `beta0` into the interacting state (Eqs. 10 and 11), and cool it with H alone.

        Each step projects imaginary time on the manifold. The paper fits each step by fidelity instead.
        """
        n = self.shape[0] * self.shape[1]
        h = jnp.real(ng.operator.Hubbard.square(self.shape, U=self.U).hopping)
        energies, V = jnp.linalg.eigh(h)
        phi = (V * jnp.exp(-self.beta0 * energies / 2)) @ V.T
        sampler = netket.thermofield_sampler(
            n, self.down, self.up, np.argwhere(np.triu(np.asarray(h), 1)),
            n_chains=self.samples, sweep_size=4 * n, machine_pow=self.power,
        )  # fmt: skip
        model = models.NeuralThermofield(jnp.stack((phi, phi)), PairOrbitals(self.channels, self.shape))
        params = model.init(jax.random.key(self.seed), jnp.zeros((1, 4 * n)))["params"]
        n_parameters = sum(v.size for v in jax.tree.leaves(params))
        # The work operator H x 1 - 1 x H0 until `beta0` is reached, and H x 1 from there on.
        work, physical = (netket.to_netket(two_layers(h, layer, self.U), sampler.hilbert) for layer in (-h, 0 * h))

        chains = sampler.init_state(model, {"params": params}, self.seed + 1)
        chains = sampler.reset(model, {"params": params}, chains)
        _, chains = sampler.sample(model, {"params": params}, state=chains, chain_length=50)
        switching = round(self.beta0 / self.step)
        rows = []
        known = velocity = jax.tree.map(jnp.zeros_like, params)
        for i in range(round(self.beta / self.step) + 1):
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
            guess = jax.tree.map(lambda d, v, k: d + self.momentum * (v - k), drift, velocity, known)
            known = drift
            # Imaginary time is beta / 2.
            params, velocity, estimate = mc.imaginary_time_step(
                model, params, work if i < switching else physical, x[:, -1], self.step / 2,
                power=self.power, shift=self.diag_shift * n_parameters, chunk=512, guess=guess,
            )  # fmt: skip
            rows.append(jnp.stack((*estimate, chains.acceptance)))
        run.save_state(measured, "parameters.eqx")
        # The first rows belong to the switching stage and carry no temperature.
        names = ("energy", "error", "variance", "effective_samples", "acceptance")
        observed = dict(zip(names, np.asarray(jnp.stack(rows[switching:])).T, strict=True))
        return {"parameters": n_parameters}, {"beta": np.arange(switching, len(rows)) * self.step, **observed}


FOUR_SITES = [Cooling(shape=(4, 1), down=2, up=2, U=8.0, channels=8, samples=1024, step=0.02, beta=1.0)]
COUPLINGS = (1, 2, 4)
COOLING = [Cooling(U=U, seed=seed) for U in COUPLINGS for seed in range(6)]
CHANGES = ({"channels": 8}, {"channels": 32}, {"samples": 8192}, {"step": 0.005})  # one at a time, for U = 4
CONVERGENCE = [Cooling(**change, seed=seed) for change in CHANGES for seed in range(2)]
SETTINGS = ["U", "channels", "samples", "step"]


def curves(runs: list[Run]) -> pd.DataFrame:
    """The cooling curves at the multiples of 0.05."""
    names = ["down", "up", "U", "channels", "samples", "power", "step", "momentum", "seed"]
    tables = []
    for run, record in zip(runs, records(runs), strict=True):
        curve = pd.DataFrame(run.load_arrays())
        multiple = (20 * curve["beta"]).round(6) % 1 == 0
        tables.append(curve[multiple].assign(**{name: record[name] for name in names})[[*names, *curve.columns]])
    return pd.concat(tables)


def four_sites(runs: list[Run]) -> pd.DataFrame:
    table = curves(runs)
    levels = ed.exact(Problem(Hubbard(U=8), Lattice.chain(4), Sector(n_dn=2, n_up=2), target="thermal"))
    return table.assign(exact=levels.thermal(table["beta"].to_numpy())["energy"])


def reference() -> pd.DataFrame:
    """Energies of 7 + 7 electrons from the shared library, at all temperatures of the paper and at zero temperature."""
    betas = np.append(np.arange(20, 403) / 100, np.inf)
    tables = []
    for U in COUPLINGS:
        problem = Problem(Hubbard(U=U), Lattice.square(4, 4), Sector(n_dn=7, n_up=7), target="thermal")
        exact = ed.ftlm(problem).thermal(betas)
        tables.append(pd.DataFrame({"U": U, "beta": betas, "energy": exact["energy"], "error": exact["energy_err"]}))
    return pd.concat(tables)


def above_reference(table: pd.DataFrame) -> pd.DataFrame:
    """The table with the column `above`, the distance of its energies from the reference."""
    lanczos = pd.read_csv(DATA / "reference.csv").rename(columns={"energy": "reference", "error": "reference_error"})
    table = table.merge(lanczos, on=["U", "beta"])
    return table.assign(above=table["energy"] - table["reference"])


def deviations() -> pd.DataFrame:
    """Mean over seeds minus the reference; `error` is the standard error over seeds."""
    runs = pd.concat([pd.read_csv(DATA / "cooling.csv"), pd.read_csv(DATA / "convergence.csv")])
    runs["beta"] = runs["beta"].round(6)  # multiples of the step with rounding errors
    means = runs.groupby([*SETTINGS, "beta"], as_index=False)["energy"].agg(energy="mean", error="sem", seeds="count")
    return above_reference(means)


def main_curves() -> pd.DataFrame:
    """The part of `deviations.csv` that belongs to the runs of the figure."""
    table = pd.read_csv(DATA / "deviations.csv")
    run = Cooling()
    return table[(table["channels"] == run.channels) & (table["samples"] == run.samples) & (table["step"] == run.step)]


def published() -> pd.DataFrame:
    return above_reference(pd.read_csv(DATA / "published.csv").query("curve == 'neural'"))


def agreement() -> pd.DataFrame:
    """Mean distance of the published energies and of ours from the reference, in windows of the inverse temperature."""
    tables = {"published": published(), "ours": main_curves()}
    windows = []
    for low, high in ((0.2, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 4)):
        inside = {name: table[table["beta"].between(low, high)] for name, table in tables.items()}
        means = pd.DataFrame({name: table.groupby("U")["above"].mean() for name, table in inside.items()})
        windows.append(means.reset_index().assign(low=low, high=high))
    return pd.concat(windows).sort_values(["U", "low"])[["U", "low", "high", *tables]]


FILES = {
    "four_sites.csv": (FOUR_SITES, four_sites),
    "cooling.csv": (COOLING, curves),
    "convergence.csv": (CONVERGENCE, curves),
    "reference.csv": (None, reference),
    "deviations.csv": (None, deviations),
    "agreement.csv": (None, agreement),
}


@ng.plotting.style()
def plot() -> None:
    """Fig. 1(C) on the left, and the distances from the reference on the right."""
    lanczos = pd.read_csv(DATA / "reference.csv")
    colors = {1: "#1f77b4", 2: "#ff7f0e", 4: "#2ca02c"}  # those of the paper
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained")
    for (U, ours), (_, theirs) in zip(main_curves().groupby("U"), published().groupby("U"), strict=True):
        line = lanczos[(lanczos["U"] == U) & np.isfinite(lanczos["beta"])]
        ground = lanczos[(lanczos["U"] == U) & np.isinf(lanczos["beta"])]["energy"].item()
        left.plot(line["beta"], line["energy"], color="black", lw=1, label="Lanczos" if U == 1 else None)
        left.errorbar(ours["beta"], ours["energy"], ours["error"], fmt=".", ms=3, lw=0.8, color=colors[U])
        left.axhline(ground, color="black", ls="--", lw=0.8)
        left.annotate(f"$U = {U:g}$", (0.1, ground), (0, 2), textcoords="offset points", fontsize=7)
        right.plot(theirs["beta"], theirs["above"], ".", ms=2, alpha=0.35, color=colors[U])
        right.plot(ours["beta"], ours["above"], color=colors[U], label=f"$U = {U:g}$")
        band = ours["above"] - ours["error"], ours["above"] + ours["error"]
        right.fill_between(ours["beta"], *band, color=colors[U], alpha=0.25, lw=0)
    left.set(xlim=(0, 4), ylim=(-22.8, 8.8), xlabel=r"$\beta$", ylabel=r"$\langle \hat{H} \rangle_\beta$")
    left.legend(loc="upper right", frameon=False)
    right.axhline(0, color="black", lw=0.8)
    right.set(xlim=(0, 4), ylim=(-0.45, 0.5), xlabel=r"$\beta$", ylabel="distance from the Lanczos energy")
    right.plot([], [], ".", ms=3, color="gray", label="paper")
    right.legend(ncols=2)
    ng.plotting.savefig(fig, HERE / "fig1c_cooling.pdf", webp=HERE / "cooling.webp")


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)

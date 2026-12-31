"""Neural-network backflow for the 4 x 4 Hubbard model, arXiv:1807.10770: Table II and Figs. 9 to 11.

    python reproduce_1807_10770.py --figures six_sites     # five small states, under a minute
    python reproduce_1807_10770.py --shard 0 8             # one eighth of the optimizations
    python reproduce_1807_10770.py --stage collect         # write the tables and draw

`README.md` explains the settings. Energies are in units of the hopping.
"""

from pathlib import Path
from typing import Literal

import flax.linen as nn
import gaussianx as ng
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import netket as nk
import numpy as np
import pandas as pd
from gaussianx import ed
from gaussianx.experiment import Config, Run, SweepOptions, make_files, records, run_cli
from gaussianx.reference import Hubbard, Lattice, Problem, Sector

from mcgaussianx import models, netket

HERE = Path(__file__).parent
DATA = HERE / "data"


class Orbitals(nn.Module):
    """One three-layer perceptron per spin, both reading all occupations as +1 or -1."""

    hidden: int
    sizes: tuple[int, int]

    @nn.compact
    def __call__(self, x):
        small = lambda key, shape, dtype: jax.random.uniform(key, shape, dtype, -0.005, 0.005)
        layer = lambda width: nn.Dense(width, param_dtype=jnp.float64, kernel_init=small, bias_init=small)
        s = 2.0 * x - 1.0
        return jnp.concatenate([layer(size)(nn.relu(layer(self.hidden)(s))) for size in self.sizes], -1)


class ChargeJastrow:
    """The factor exp(-1/2 sum_ij v_ij n_i n_j) in front of another model, for total site occupations n."""

    def __init__(self, base):
        self.base = base

    def init(self, rngs, x, **options):
        n = jnp.shape(x)[-1] // 2
        return {"params": {"base": self.base.init(rngs, x, **options)["params"], "v": jnp.zeros((n, n))}}

    def apply(self, variables, x, *, mutable=False, **_):
        params = variables["params"]
        n = sum(jnp.split(jnp.asarray(x, params["v"].dtype), 2, axis=-1))
        out = self.base.apply({"params": params["base"]}, x) - 0.5 * jnp.einsum("...i,ij,...j->...", n, params["v"], n)
        return out if mutable is False else (out, {})


class Optimization(Config):
    """Search for the ground state with one ansatz, and the energy of the result on fresh Markov chains."""

    shape: tuple[int, int] = (4, 4)
    down: int = 7
    up: int = 7
    U: float = 8.0
    ansatz: Literal["slater", "controlled", "backflow"] = "backflow"
    """A determinant, a spin-controlled rotation of it, or its neural backflow."""
    reference: Literal["hartree_fock", "free"] = "hartree_fock"
    """Initial determinant: unrestricted Hartree-Fock, or occupied eigenstates of the hopping."""
    jastrow: bool = False
    """Multiply by the charge Jastrow factor that Table I includes in every wavefunction."""
    hidden: int = 256
    """Hidden neurons of each of the two networks."""
    steps: int = 2000
    samples: int = 2048
    chains: int = 512
    rate: float = 0.02
    diag_shift: float = 1e-3
    seed: int = 0
    validation: int = 2**18

    @property
    def sites(self) -> int:
        return self.shape[0] * self.shape[1]

    def determinant(self, H):
        """The initial determinant. Its orbitals are optimized together with the network.

        Hartree-Fock takes the lowest of the states found from 16 random starts.
        """
        if self.reference == "hartree_fock":
            frame = lambda key, columns: jnp.linalg.qr(jax.random.normal(key, (self.sites, columns)))[0]
            frames = jax.vmap(frame, (0, None), 0)
            keys = jax.random.split(jax.random.key(1000 + self.seed), (2, 16))
            starts = ng.vqs.SpinSlater(frames(keys[0], self.down), frames(keys[1], self.up))
            return ng.minimizers.minimize_multistart(H, starts, max_steps=2000).checked().value
        keys = jax.random.split(jax.random.key(2000 + self.seed), 2)
        noise = [jax.random.normal(key, (self.sites, self.sites)) for key in keys]
        # The perturbation only selects orbitals in the partially filled shell.
        down, up = (jnp.linalg.eigh(jnp.real(H.hopping) + 1e-6 * (a + a.T))[1] for a in noise)
        return ng.vqs.SpinSlater(down[:, : self.down], up[:, : self.up])

    def model(self, determinant):
        if self.ansatz == "slater":
            state = models.KetModel(determinant)
        elif self.ansatz == "controlled":
            zero = ng.transformations.SpinControlledRotation.zero(self.sites)
            state = models.KetModel(ng.vqs.NonGaussian(determinant, zero))
        else:
            sizes = determinant.down.size, determinant.up.size
            state = models.NeuralBackflow(determinant, Orbitals(self.hidden, sizes))
        return ChargeJastrow(state) if self.jastrow else state

    def compute(self, run: Run) -> tuple[dict, dict]:
        H = ng.operator.Hubbard.square(self.shape, U=self.U)
        hilbert = netket.fermions(self.sites, self.down, self.up)
        h = netket.to_netket(H, hilbert)
        edges = [(int(i), int(j)) for i, j in np.argwhere(np.triu(np.asarray(H.hopping), 1))]
        sampler = nk.sampler.MetropolisFermionHop(
            hilbert, graph=nk.graph.Graph(edges=edges), n_chains=self.chains, sweep_size=2 * (self.down + self.up)
        )
        state = nk.vqs.MCState(
            sampler, self.model(self.determinant(H)),
            n_samples=self.samples, n_discard_per_chain=8, seed=self.seed, sampler_seed=self.seed + 1,
        )  # fmt: skip
        decay = lambda step: self.rate / (1 + step / (0.25 * self.steps))
        driver = nk.driver.VMC_SR(
            h, nk.optimizer.Sgd(decay), diag_shift=self.diag_shift, momentum=0.9, variational_state=state, mode="real"
        )
        log = nk.logging.RuntimeLog()
        stop = netket.stop_outside_spectrum(H, self.down, self.up)
        try:
            driver.run(self.steps, out=log, show_progress=False, callback=stop)
        except FloatingPointError as error:
            print(self, error)
            return {"failed_step": driver.step_count}, {}
        run.save_state(state.parameters, "parameters.eqx")
        fresh = netket.independent_state(
            state, n_samples=self.validation, n_discard_per_chain=200, chunk_size=8192, seed=self.seed + 101
        )
        energy = log.data["Energy"]
        history = {"energy": np.real(np.asarray(energy["Mean"])), "variance": np.asarray(energy["Variance"])}
        return netket.summary(fresh, h), history


FILLINGS = (6, 7, 8)  # electrons per spin
SEEDS = range(4)


def optimizations(ansatz: str, seeds=SEEDS, fillings=FILLINGS, **settings) -> list[Optimization]:
    return [Optimization(down=n, up=n, ansatz=ansatz, seed=seed, **settings) for n in fillings for seed in seeds]


# Table II needs the runs with 2000 steps for the determinant with a Jastrow factor, and for the backflow those with
# 8000 steps from the orbitals of free electrons. The others show how the result depends on the start and the length.
WIDEST = [
    *(run for ansatz in ("slater", "controlled", "backflow") for run in optimizations(ansatz, range(3))),
    *(run for ansatz in ("slater", "backflow") for run in optimizations(ansatz, range(3), jastrow=True)),
    *optimizations("backflow", fillings=(7,), jastrow=True, reference="free"),
    *(
        run
        for ansatz in ("slater", "backflow")
        for reference in ("hartree_fock", "free")
        for run in optimizations(ansatz, jastrow=True, reference=reference, steps=8000)
    ),
]
NARROWER = [
    run
    for hidden in (8, 16, 32, 64, 128)
    for run in optimizations("backflow", jastrow=True, reference="free", steps=8000, hidden=hidden)
]
SIX_SITES = [
    run
    for jastrow, kinds in ((False, ("slater", "controlled", "backflow")), (True, ("slater", "backflow")))
    for ansatz in kinds
    for run in optimizations(
        ansatz, (0,), (2,), shape=(2, 3), jastrow=jastrow,
        hidden=16, steps=100, samples=512, chains=64, validation=2**14,
    )
]  # fmt: skip


def exact_energy(shape: tuple[int, int], electrons: int, U: float = 8.0) -> float:
    """Ground-state energy with this number of electrons per spin, from the shared library of exact results."""
    return ed.exact(Problem(Hubbard(U=U), Lattice.square(*shape), Sector(n_dn=electrons, n_up=electrons))).energy


def energies(runs: list[Run]) -> pd.DataFrame:
    settings = ["down", "up", "ansatz", "jastrow", "reference", "hidden", "steps", "seed"]
    results = ["energy", "error", "variance", "rhat", "failed_step"]
    return pd.DataFrame(records(runs)).reindex(columns=[*settings, *results])


def six_sites(runs: list[Run]) -> pd.DataFrame:
    return energies(runs).assign(exact=exact_energy((2, 3), 2)).drop(columns="failed_step")


def exact() -> pd.DataFrame:
    return pd.DataFrame({"down": n, "up": n, "energy": exact_energy((4, 4), n)} for n in FILLINGS)


def percent(name: str) -> pd.DataFrame:
    """A table of energies with their relative errors in percent."""
    table = pd.read_csv(DATA / name)
    exact = table["down"].map(pd.read_csv(DATA / "exact.csv").set_index("down")["energy"])
    return table.assign(percent=100 * (table["energy"] - exact) / exact.abs())


def mean_over_seeds(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and range over the runs that finished, whose number is `seeds`."""
    return table.groupby(by, as_index=False).agg(
        percent=("percent", "mean"), lowest=("percent", "min"), highest=("percent", "max"),
        variance=("variance", "mean"), seeds=("percent", "count"),
    )  # fmt: skip


def table2() -> pd.DataFrame:
    """Relative errors in percent of the two states in Table II."""
    runs = percent("energies.csv").query("jastrow")
    slater = runs.query("ansatz == 'slater' and steps == 2000")
    backflow = runs.query("ansatz == 'backflow' and steps == 8000 and reference == 'free'")
    ours = mean_over_seeds(pd.concat([slater, backflow]), ["down", "ansatz"]).drop(columns="variance")
    paper = pd.read_csv(DATA / "published_tables.csv").query("source == 'Table II'")
    names = {"slater_jastrow_percent": "slater", "backflow_percent": "backflow"}
    paper = paper.assign(ansatz=paper["quantity"].map(names)).rename(columns={"value": "published"})
    return ours.merge(paper[["down", "ansatz", "published"]], on=["down", "ansatz"])


def widths() -> pd.DataFrame:
    """Figs. 9 to 11: relative error in percent and variance for each number of hidden neurons."""
    runs = pd.concat([percent("narrower.csv"), percent("energies.csv")])
    runs = runs.query("jastrow and ansatz == 'backflow' and steps == 8000 and reference == 'free'")
    paper = pd.read_csv(DATA / "published_figures.csv").drop(columns=["up", "error"])
    paper = paper.rename(columns={"percent": "published", "variance": "published_variance"})
    return mean_over_seeds(runs, ["down", "hidden"]).merge(paper, on=["down", "hidden"], how="left")


FILES = {
    "energies.csv": (WIDEST, energies),
    "narrower.csv": (NARROWER, energies),
    "six_sites.csv": (SIX_SITES, six_sites),
    "exact.csv": (None, exact),
    "table2.csv": (None, table2),
    "fig9_11.csv": (None, widths),
}


@ng.plotting.style()
def plot() -> None:
    """Figs. 9 to 11 side by side, with the published values as stars. Bars go from the lowest to the highest seed."""
    table = pd.read_csv(DATA / "fig9_11.csv")
    # Ranges of the variance and of the error for each filling
    limits = {6: ((0, 1.1), (0.4, 1.8)), 7: ((0, 2), (1.2, 4.9)), 8: ((0, 1.5), (2.5, 5.6))}
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.9), layout="constrained")
    for (above, below), (n, rows) in zip(axes.T, table.groupby("down"), strict=True):
        spread = rows[["percent", "lowest", "highest"]].to_numpy().T
        bars = np.abs(spread[1:] - spread[0])
        ratio = 32 / rows.hidden  # 32 input neurons, one for each site and spin
        for ax, ours, published in ((above, ratio, ratio), (below, rows.variance, rows.published_variance)):
            ax.plot(published, rows.published, "*", color=ng.plotting.BLUE, ms=6, label="paper")
            ax.errorbar(ours, rows.percent, bars, fmt="o", color=ng.plotting.RUST, mfc="white", ms=4, label="this work")
            ax.set(ylim=limits[n][1])
        above.set(title=f"$n = {n / 8:g}$", xlim=(0, 4.2), xlabel="input / hidden neurons")
        below.set(xlim=limits[n][0], xlabel="variance")
    for ax in axes[:, 0]:
        ax.set_ylabel("percentage relative error")
    axes[0, 0].legend(loc="upper left")
    ng.plotting.savefig(fig, HERE / "fig9_11.pdf", webp=HERE / "fig9_11.webp")


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)

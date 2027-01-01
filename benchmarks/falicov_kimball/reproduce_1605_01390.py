r"""Table I and Figs. 1 to 4 of arXiv:1605.01390: the half-filled Falicov-Kimball model on a square lattice.

    python reproduce_1605_01390.py --shard 0 8       # one eighth of the Markov chains, on a GPU
    python reproduce_1605_01390.py --stage collect   # write the tables and draw

Electrons hop between the sites of a periodic L x L lattice and meet immobile ions with the occupations w_i = 0, 1:
H = -sum c^+_i c_j + U sum n_i w_i - (U / 2) sum (n_i + w_i). `README.md` explains the settings. Energies and
temperatures are in units of the hopping, and energies of the electrons count from the chemical potential.
"""

from functools import cache, partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from figures_1605 import FIGURES
from gaussianx.experiment import Config, SweepOptions, draw_figures, make_files, read_data, run_cli
from gaussianx.geometry import eigh
from gaussianx.lattice import PeriodicLattice
from scipy.optimize import curve_fit
from scipy.stats import sem

import mcgaussianx as mc

HERE = Path(__file__).parent
DATA = HERE / "data"
BROADENING = 5e-4  # half width of the Lorentzians at half of their height
WIDTHS = np.array([5e-4, 5e-3])  # those for the inverse participation ratio at the Fermi level
OMEGA = np.linspace(-6, 6, 241)
BINS = np.linspace(-6.025, 6.025, 242)  # around the energies `OMEGA`, for the density of states
FREQUENCIES = np.geomspace(1e-4, 10, 101)
NEAR = np.linspace(0, 0.1, 21)  # bins for the distance of the levels from the Fermi level
WINDOW = 8  # number of these bins that count for the density of states at the Fermi level
# Bins of the published histograms of the energy
EDGES = {
    12: np.linspace(-0.95504, -0.93889, 25), 16: np.linspace(-0.95392, -0.94137, 26),
    24: np.linspace(-0.95112, -0.94304, 51),
}  # fmt: skip


class Lattice(NamedTuple):
    """Interaction and matrices of one lattice."""

    U: jax.Array
    hopping: jax.Array
    signs: jax.Array
    """+1 and -1 on the two sublattices."""
    current: jax.Array
    """The current along x is i times this antisymmetric matrix."""


def one_body(lattice: Lattice, w):
    return lattice.hopping + jnp.diag(lattice.U * w)


def ions(lattice: Lattice, w):
    return -lattice.U / 2 * jnp.sum(w)


@cache
def lattice_and_sampler(L: int, sweeps: int) -> tuple[Lattice, mc.Metropolis]:
    square = PeriodicLattice.square(L, L)
    step = np.zeros((L * L, L * L))
    step[square.translate((1, 0)), np.arange(L * L)] = 1
    matrices = square.hopping_matrix(), square.sublattice_signs(), step - step.T
    sweep = mc.LocalSweep(mc.flip((0, 1)), np.arange(L * L)[:, None], repeat=sweeps)
    return Lattice(jnp.nan, *(jnp.asarray(a, float) for a in matrices)), mc.Metropolis([sweep])


def lorentzians(x, width=BROADENING):
    return width / jnp.pi / (x**2 + width**2)


def order(state, w):
    """Order parameter, energy per site, its temperature derivative at fixed ions, and states at the Fermi level.

    `participation` is the inverse participation ratio of these states, the sum of |psi_i|^4 over the sites.
    """
    levels, modes = eigh(one_body(state.params, w) - state.mu * jnp.eye(len(w)))
    f = jax.nn.sigmoid(-state.beta * levels)
    m = abs(state.params.signs @ w) / len(w)
    energy = (levels @ f + ions(state.params, w)) / len(w)
    near = lorentzians(levels, WIDTHS[:, None])
    return {
        "m": m,
        "m2": m**2,
        "m4": m**4,
        "energy": energy,
        "energy2": energy**2,
        "slope": state.beta**2 * jnp.sum(levels**2 * f * (1 - f)) / len(w),
        "participation": near @ jnp.sum(modes**4, axis=0) / jnp.sum(near, axis=1),
        "levels": jnp.histogram(abs(levels), NEAR)[0] / len(w),
    }


def spectrum(state, w):
    """Density of states, inverse participation ratio, and conductivity along x for one configuration of the ions."""
    levels, modes = eigh(one_body(state.params, w) - state.mu * jnp.eye(len(w)))
    f = jax.nn.sigmoid(-state.beta * levels)
    peaks = lorentzians(OMEGA[:, None] - levels)
    # Modes m, n absorb at the frequency levels[m] - levels[n]. Pairs with equal levels belong to the Drude peak.
    current = modes.T @ state.params.current @ modes
    gap = levels[:, None] - levels
    apart = gap > 1e-9
    weight = jnp.pi * current**2 * jnp.where(apart, (f - f[:, None]) / jnp.where(apart, gap, 1), 0) / len(w)
    # Sum rule: the integral of the conductivity over all frequencies, with the Drude peak, is pi times `kinetic`,
    # minus the energy per site of the bonds along x.
    bonds = state.params.hopping * (state.params.current != 0)
    kinetic = -jnp.sum(modes * f * (bonds @ modes)) / len(w)
    return {
        "dos": jnp.histogram(levels, BINS)[0] / len(w) / (BINS[1] - BINS[0]),
        "participation": peaks @ jnp.sum(modes**4, axis=0) / jnp.sum(peaks, axis=1),
        "sigma": jax.lax.map(lambda omega: jnp.sum(weight * lorentzians(omega - gap)), jnp.asarray(FREQUENCIES)),
        "drude": jnp.pi * kinetic - 2 * jnp.sum(weight),
    }


class Chains(Config):
    """Markov chains of the ions on an L x L lattice. Half of them start in an ordered state."""

    L: int
    U: float
    T: float
    chains: int
    warmup: int
    """Steps before the first draw. A step consists of `sweeps` sweeps."""
    draws: int
    """Measurements, one after every step."""
    sweeps: int = 5
    seed: int = 0

    def sample(self, observe) -> tuple[dict, dict]:
        """Values of `observe` with the axes (chain, draw), and numbers that describe the chains."""
        lattice, sampler = lattice_and_sampler(self.L, self.sweeps)
        lattice = lattice._replace(U=jnp.asarray(self.U))
        state = mc.ClassicalField(jnp.asarray(1 / self.T), jnp.asarray(self.U / 2), lattice, one_body, ions)
        # |level| <= 4 + U / 2 for every configuration.
        state = state.with_contour(4 + self.U / 2, 1e-4)
        key, start = jax.random.split(jax.random.key(self.seed))
        ordered = jnp.tile((lattice.signs + 1) / 2, (self.chains // 2, 1))
        chains = sampler.init(key, state, jnp.concatenate([ordered, jax.random.bernoulli(start, shape=ordered.shape)]))
        chains = sampler.warmup(state, chains, self.warmup)
        chains, values = sampler.run(state, chains, self.draws, observe=observe, chunk=2048 // self.L)
        return jax.device_get(values), {"acceptance": float(chains.acceptance[0]), "drift": float(chains.drift)}


class Order(Chains):
    """Averages over `blocks` parts of every chain, or single values if every draw is a block."""

    blocks: int = 8

    def compute(self, run):
        values, metrics = self.sample(order)
        rhat = float(mc.estimate(values["energy"]).rhat)
        parts = {k: v.reshape(self.chains, self.blocks, -1, *v.shape[2:]).mean(axis=2) for k, v in values.items()}
        return metrics | {"rhat": rhat}, parts


class Spectrum(Chains):
    """Spectrum and conductivity, averaged over every chain."""

    def compute(self, run):
        values, metrics = self.sample(spectrum)
        return metrics, {name: value.mean(axis=1) for name, value in values.items()}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def steps(start: float, stop: float, step: float) -> list[float]:
    """Decimal numbers from `start` to `stop`, both included."""
    return [round(start + i * step, 10) for i in range(round((stop - start) / step) + 1)]


SIZES = 16, 24, 32, 48


def electrons(kind, L: int, U: float, T: float):
    """Runs above the transition, which need more steps before the first draw close to it."""
    chains = {16: 128, 24: 32, 32: 16, 48: 4}[L]
    return kind(L=L, U=U, T=T, chains=chains, warmup=40 if T < 0.2 else 10, draws=24 if L == 48 else 40)


# Figs. 2(a-f) and 3(a-e): one spectrum for every size, interaction and temperature.
SPECTRA = {(U, 0.15): [electrons(Spectrum, L, U, 0.15) for L in SIZES] for U in (1.0, 3.5, 5.25, 6.0)}
SPECTRA |= {(U, 0.5): [electrons(Spectrum, L, U, 0.5) for L in SIZES] for U in (1.0, 5.2)}
HOPPING = [electrons(Spectrum, 24, 5.2, T) for T in (0.2, 0.35, 0.5, 1.0, 2.0)]
DRUDE = [electrons(Spectrum, 16, U, 0.5) for U in [0.0, 0.02, 0.1, 0.5, *steps(1, 3.4, 0.2), *steps(3.5, 5, 0.1)]]

# Fig. 2(g): inverse participation ratio at the Fermi level for the interactions of the published points.
NARROW = steps(1, 5, 0.25)
WIDE = [*steps(1, 3.4, 0.4), *steps(3.6, 5, 0.2)]
INTERACTIONS = {(T, L): NARROW for T in (0.15, 0.2, 0.25) for L in SIZES}
INTERACTIONS |= {(T, L): WIDE for T in (0.5, 2.0) for L in SIZES}
INTERACTIONS[2.0, 48] = [*steps(1, 2.6, 0.4), 3.2, *steps(3.5, 4.5, 0.2), 5.0]
PARTICIPATION = [electrons(Order, L, U, T) for (T, L), us in INTERACTIONS.items() for U in us]

# Fig. 2(h) and the Mott line of Fig. 1: levels near the Fermi level of 16 x 16 lattices. For large U they are so rare
# that a point needs ten million levels.
FINE = [*steps(1, 3.4, 0.2), *steps(3.5, 5.2, 0.1), *steps(5.4, 7.4, 0.2)]
RARE = [(U, T) for T in (0.15, 0.2, 0.25, 0.5, 2.0) for U in FINE]
RARE += [(U, T) for T in (0.3, 0.35, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0) for U in steps(6, 7.4, 0.2)]
LEVELS = [
    Order(L=16, U=U, T=T, chains=128, warmup=50, draws=320, sweeps=2) if U > 5 else electrons(Order, 16, U, T)
    for U, T in RARE
]

# Line of Fig. 1 between weak localization and the Anderson insulator: inverse participation ratio on two lattices.
CROSSOVER = [
    electrons(Order, L, U, T)
    for T, first in {0.3: 3.5, 0.35: 3.5, 1.0: 4.0, 5.0: 4.0, 100.0: 4.0}.items()
    for U in steps(first, 5, 0.25)
    for L in (16, 32)
]

# Fig. 1 and Table I: nine temperatures around the published transition temperature for each interaction.
TRANSITIONS = {
    0.25: 0.0122, 0.5: 0.0277, 1.0: 0.0592, 2.0: 0.1111, 3.0: 0.1370, 3.5: 0.1401, 4.0: 0.1414, 4.5: 0.1395,
    5.0: 0.1356, 6.0: 0.1281, 7.0: 0.1189, 8.0: 0.1099, 9.0: 0.1019, 10.0: 0.0944, 11.0: 0.0879, 12.0: 0.0824,
    14.0: 0.0729, 16.0: 0.0657, 18.0: 0.0594, 20.0: 0.0544,
}  # fmt: skip
TABLE = 3.0, 5.0, 7.0, 10.0, 12.0


def critical(L: int, U: float, T: float) -> Order:
    return Order(L=L, U=U, T=T, chains=64, warmup=60, draws=240)


NEAR_TRANSITION = [
    critical(L, U, round(x * T, 6))
    for U, T in TRANSITIONS.items()
    for x in steps(0.94, 1.06, 0.015)
    for L in ((8, 12, 16) if U in TABLE else (8, 12))
]

# Fig. 4(a-d) at U = 6 for the temperatures of the published points
TEMPERATURES = [*steps(0.1, 0.12, 0.005), *steps(0.1212, 0.1312, 0.0002), *steps(0.135, 0.2, 0.005)]
ORDERING = [critical(L, 6.0, T) for L in (8, 12, 16) for T in TEMPERATURES]
HISTOGRAMS = [Order(L=L, U=0.5, T=0.0274, chains=32, warmup=60, draws=800, blocks=800) for L in (12, 16, 24)]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def order_of(run) -> dict:
    """Specific heat, susceptibility and Binder cumulant of the order parameter sum (-1)^r w_r / V."""
    c, a = run.config, run.load_arrays()
    V = c.L**2
    found = {
        "heat": mc.jackknife(lambda s, e, e2: s + V * (e2 - e**2) / c.T**2, a["slope"], a["energy"], a["energy2"]),
        "susceptibility": mc.jackknife(lambda m, m2: V * (m2 - m**2), a["m"], a["m2"]),
        "square": mc.jackknife(lambda m2: V * m2, a["m2"]),
        "binder": mc.jackknife(lambda m2, m4: 1 - m4 / (3 * m2**2), a["m2"], a["m4"]),
    }
    columns = {name: x.mean for name, x in found.items()} | {f"{name}_error": x.error for name, x in found.items()}
    return {"L": c.L, "U": c.U, "T": c.T} | columns | {"rhat": run.metrics["rhat"]}


def ordering(runs) -> pd.DataFrame:
    return pd.DataFrame(order_of(run) for run in runs)


def inverse_participation(runs) -> pd.DataFrame:
    """Fig. 2(g): inverse participation ratio at the Fermi level for both widths of the Lorentzians."""
    rows = []
    for run in runs:
        c = run.config
        found = mc.estimate(run.load_arrays()["participation"])
        row = {"L": c.L, "U": c.U, "T": c.T}
        for name, value, error in zip(("ipr", "ipr_wide"), found.mean, found.error, strict=True):
            row |= {name: value, f"{name}_error": error}
        rows.append(row | {"rhat": run.metrics["rhat"]})
    return pd.DataFrame(rows)


def levels(runs) -> pd.DataFrame:
    """Fig. 2(h): share of the levels that lie within 0.04 of the Fermi level."""
    rows = []
    for run in runs:
        c = run.config
        dos = mc.estimate(run.load_arrays()["levels"][..., :WINDOW].sum(axis=-1))
        error = dos.error if dos.mean > 0 else np.nan
        rows.append({"L": c.L, "U": c.U, "T": c.T, "dos": dos.mean, "dos_error": error, "rhat": run.metrics["rhat"]})
    return pd.DataFrame(rows)


def chain_means(runs, omega: np.ndarray, **names: str) -> xr.Dataset:
    """Means over the chains for each interaction, size and frequency. `names` describes the arrays to take."""
    axes = {"U": [U for U, _ in runs], "L": list(SIZES), "omega": omega}
    arrays = [[run.load_arrays() for run in row] for row in runs.values()]
    return xr.Dataset(
        {
            name: (list(axes), [[a[name].mean(axis=0) for a in row] for row in arrays], {"long_name": text})
            for name, text in names.items()
        },
        axes,
    )


def spectra(runs) -> xr.Dataset:
    """Fig. 2(a-f) at T = 0.15."""
    found = chain_means(runs, OMEGA, dos="density of states per site", participation="inverse participation ratio")
    return found.rename(participation="ipr")


def conductivity(runs) -> xr.Dataset:
    """Fig. 3(a-d) at T = 0.5."""
    return chain_means(runs, FREQUENCIES, sigma="real part of the conductivity")


def weights(runs) -> pd.DataFrame:
    """Fig. 3(e, f): conductivity at the frequency 0.01, and Drude weight."""
    rows = []
    for run in runs:
        c, a = run.config, run.load_arrays()
        found = {"sigma": a["sigma"][:, FREQUENCIES.searchsorted(0.0099)], "drude": a["drude"]}
        row = {"L": c.L, "U": c.U, "T": c.T}
        for name, chains in found.items():
            row |= {name: chains.mean(), f"{name}_error": sem(chains)}
        rows.append(row)
    return pd.DataFrame(rows)


def energies(runs) -> pd.DataFrame:
    """Fig. 4(e): distribution of the energy per site in the bins of the published histograms."""
    tables = []
    for run in runs:
        L = run.config.L
        density, edges = np.histogram(run.load_arrays()["energy"], EDGES[L], density=True)
        tables.append(pd.DataFrame({"L": L, "energy": (edges[1:] + edges[:-1]) / 2, "density": density}))
    return pd.concat(tables)


def resampled(fit, values, errors, draws: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Result of `fit(values)`, and its standard error from values with normal noise of the given size."""
    rng = np.random.default_rng(0)
    noisy = np.array([fit(rng.normal(values, errors)) for _ in range(draws)])
    return np.asarray(fit(values)), noisy.std(axis=0, ddof=1)


def crossing(x, values, errors) -> tuple[float, float]:
    """Point where two curves meet, and its standard error. Each row of `values` is fitted by a cubic polynomial.

    If the polynomials meet several times, the point next to the middle of the scan counts.
    """

    def meet(values):
        a, b = (np.polynomial.Polynomial.fit(x, y, 3, w=1 / e) for y, e in zip(values, errors, strict=True))
        roots = (a - b).roots()
        inside = roots.real[(abs(roots.imag) < 1e-9) & (roots.real > x.min()) & (roots.real < x.max())]
        return min(inside, key=lambda root: abs(root - x.mean()), default=np.nan)

    point, error = resampled(meet, values, errors)
    return float(point), float(error)


def first_meeting(x, values) -> float:
    """Smallest x at which the second curve reaches the first one or, if it stays below, the x where it is closest."""
    ratio = values[1] / values[0]
    k = np.argmax(ratio >= 1)
    if k == 0:  # from the first x on, or never
        return x[0] if ratio[0] >= 1 else x[ratio.argmax()]
    return np.interp(1, ratio[k - 1 : k + 1], x[k - 1 : k + 1])


def curves(table: pd.DataFrame, x: str, y: str, sizes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Common abscissae, values and errors of the column `y` for several lattices."""
    values, errors = (
        table.pivot(index=x, columns="L", values=name)[list(sizes)].dropna() for name in (y, f"{y}_error")
    )
    return values.index.to_numpy(), values.to_numpy().T, errors.to_numpy().T


def scaling(near: pd.DataFrame, guess: float) -> tuple[np.ndarray, np.ndarray]:
    """T_c, nu and gamma from the data of three lattices at temperatures near `guess`, and their standard errors.

    The Binder cumulant is a cubic polynomial of x = (T / T_c - 1) L^(1/nu), and the square of the order parameter
    is L^(gamma/nu) times another one.
    """
    L, T = near["L"].to_numpy(float), near["T"].to_numpy()

    def cubic(T, T_c, y, *c):
        return np.polynomial.polynomial.polyval((T / T_c - 1) * L**y, c)

    def fit(values):
        binder, square = np.split(values, 2)
        (T_c, y, *_), _ = curve_fit(cubic, T, binder, [guess, 1, 0.6, -1, 0, 0], near["binder_error"])
        scaled = lambda T, ratio, *c: L**ratio * cubic(T, T_c, y, *c)
        (ratio, *_), _ = curve_fit(scaled, T, square, [1.75, 0.2, -1, 0, 0], near["square_error"])
        return T_c, 1 / y, ratio / y

    values, errors = near[["binder", "square"]], near[["binder_error", "square_error"]]
    return resampled(fit, values.to_numpy().T.ravel(), errors.to_numpy().T.ravel())


def table1() -> pd.DataFrame:
    """Table I: transition temperature and exponents."""
    table, names, rows = read_data(DATA / "fig1_ordering.csv"), ["T_c", "nu", "gamma"], []
    for U in TABLE:
        found, error = scaling(table[table["U"] == U], TRANSITIONS[U])
        rows.append({"U": U} | dict(zip(names, found)) | dict(zip([f"{name}_error" for name in names], error)))
    return pd.DataFrame(rows)


def phase_diagram() -> pd.DataFrame:
    """Lines of Fig. 1, with the standard error of T for the transition and of U for the border of the localization.

    At the transition the Binder cumulants of the 8 x 8 and 12 x 12 lattices cross. The Mott line lies between the
    largest interaction with a share of more than 1e-7 of the levels near the Fermi level and the next one. On the
    third line the inverse participation ratio at the Fermi level on 32 x 32 lattices reaches that on 16 x 16
    lattices, or comes closest to it.
    """
    rows = []
    for U, near in read_data(DATA / "fig1_ordering.csv").groupby("U"):
        T_c, error = crossing(*curves(near, "T", "binder", (8, 12)))
        rows.append({"line": "transition", "U": U, "T": T_c, "error": error})
    for T, table in read_data(DATA / "fig2_levels.csv").groupby("T"):
        rows.append({"line": "Mott", "U": table["U"][table["dos"] > 1e-7].max() + 0.1, "T": T})
    for T, near in read_data(DATA / "fig2_ipr.csv").groupby("T"):
        interactions, *data = curves(near, "U", "ipr", (16, 32))
        U, error = resampled(partial(first_meeting, interactions), *data)
        rows.append({"line": "localization", "U": U, "T": T, "error": error})
    return pd.DataFrame(rows)


# Published panels: our table, its column and abscissa, the columns that tell the curves apart, and the published unit
PANELS = {
    "transition": ("fig1_lines.csv", "T", "U", ["line"], 1),
    "Mott localization": ("fig1_lines.csv", "U", "T", ["line"], 1),
    "2a 2b 2c": ("fig2_spectra.nc", "dos", "omega", ["U", "L"], 0.1),
    "2d 2e 2f": ("fig2_spectra.nc", "ipr", "omega", ["U", "L"], 0.1),
    "2g": ("fig2_ipr.csv", "ipr", "U", ["T", "L"], 1),
    "2h": ("fig2_levels.csv", "dos", "U", ["T"], 1),
    "3a 3b 3c 3d": ("fig3_conductivity.nc", "sigma", "omega", ["U", "L"], 1),
    "3e": ("fig3_weights.csv", "sigma", "T", ["U"], 1e-3),
    "4a": ("fig4_ordering.csv", "heat", "T", ["L"], 1),
    "4b": ("fig4_ordering.csv", "susceptibility", "T", ["L"], 1),
    "4c": ("fig4_ordering.csv", "binder", "T", ["L"], 1),
    "4e": ("fig4_energies.csv", "density", "energy", ["L"], 1),
}


def agreement() -> pd.DataFrame:
    """Median of the ratio between our values and the published ones, and of the distance of this ratio from 1.

    `within` is the share of the points that differ by less than two standard errors, where the paper has error bars.
    Points with the published value zero are left out.
    """
    points = read_data(DATA / "published_figures.csv").assign(setting="")
    # The caption of Fig. 2 has another interaction than the panels (c) and (f).
    points = pd.concat([points, points[points["figure"].isin(["2c", "2f"])].assign(U=5.25, setting="U = 5.25")])
    points = points.assign(omega=points["x"], energy=points["x"])
    lines = read_data(DATA / "published_phase_diagram.csv")
    lines = lines[(lines["line"] != "localization") | (lines["T"] > 0.14)]  # our lowest temperature is 0.15
    height = lines["T"].where(lines["line"] == "transition", lines["U"])
    points = pd.concat([lines.assign(figure=lines["line"], setting="", y=height), points])
    parts = []
    for panels, (file, column, x, names, unit) in PANELS.items():
        table = read_data(DATA / file)
        if isinstance(table, xr.Dataset):
            table = table.to_dataframe().reset_index()
        for key, curve in points[points["figure"].isin(panels.split())].groupby(names):
            ours = table[(table[names] == pd.Series(key, names)).all(axis=1)].sort_values(x)
            errors = ours.get(f"{column}_error", 0 * ours[column])
            value, error = (np.interp(curve[x], ours[x], y) / unit for y in (ours[column], errors))
            parts.append(curve.assign(ours=value, ours_error=error))
    both = pd.concat(parts)
    both = both[both["y"] > 0]
    ratio = both["ours"] / both["y"]
    close = abs(both["ours"] - both["y"]) < 2 * np.hypot(both["error"], both["ours_error"])
    both = both.assign(ratio=ratio, distance=abs(ratio - 1), within=close.where(both["error"].notna()))
    return (
        both.groupby(["figure", "setting"], sort=False)
        .agg(
            points=("ratio", "size"),
            ratio=("ratio", "median"),
            distance=("distance", "median"),
            within=("within", "mean"),
        )
        .reset_index()
    )


FILES = {
    "fig1_ordering.csv": (NEAR_TRANSITION, ordering),
    "fig2_spectra.nc": ({key: runs for key, runs in SPECTRA.items() if key[1] == 0.15}, spectra),
    "fig2_ipr.csv": (PARTICIPATION + CROSSOVER, inverse_participation),
    "fig2_levels.csv": (LEVELS, levels),
    "fig3_conductivity.nc": ({key: runs for key, runs in SPECTRA.items() if key[1] == 0.5}, conductivity),
    "fig3_weights.csv": (HOPPING + DRUDE, weights),
    "fig4_ordering.csv": (ORDERING, ordering),
    "fig4_energies.csv": (HISTOGRAMS, energies),
    "fig1_lines.csv": (None, phase_diagram),
    "table1.csv": (None, table1),
    "agreement.csv": (None, agreement),
}


def main(options: SweepOptions) -> None:
    plot = partial(draw_figures, FIGURES, DATA, HERE / "{}.pdf", HERE / "{}.webp")
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)

"""Deviation table and figure for arXiv:2512.04663, Fig. 1(C), from the CSV files in `data/`."""

from pathlib import Path

import gaussianx as ng
import matplotlib.pyplot as plt
import pandas as pd
from gaussianx import experiment as ex

HERE = Path(__file__).parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/nys_2025_fermionic_gibbs"
SETTINGS = ["U", "channels", "samples", "step"]


def deviations(runs: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds minus the reference; `error` is the standard error over seeds."""
    # The times are multiples of the step, so round them before matching.
    runs = runs.assign(beta=runs.beta.round(6))
    means = runs.groupby([*SETTINGS, "beta"]).energy.agg(energy="mean", error="sem", seeds="count").reset_index()
    exact = reference[["U", "beta", "energy", "error"]].rename(columns={"energy": "reference", "error": "reference_error"})
    table = means.merge(exact, on=["U", "beta"])
    return table.assign(deviation=table.energy - table.reference)


def main() -> None:
    cooling = pd.read_csv(HERE / "data/cooling.csv")
    reference = pd.read_csv(HERE / "data/reference.csv")
    runs = pd.concat([cooling, pd.read_csv(HERE / "data/convergence.csv")])
    table = deviations(runs, reference)
    ex.write_rows(HERE / "data/deviations.csv", table)

    curves = cooling.assign(beta=cooling.beta.round(6)).groupby(["U", "beta"]).energy.mean()
    main_runs = deviations(cooling, reference)
    with ng.plotting.style():
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
        for i, U in enumerate((1.0, 2.0, 4.0)):
            color, exact = f"C{i}", reference[reference.U == U]
            left.plot(curves[U].index, curves[U], color=color, label=f"$U={U:g}$")
            left.plot(exact.beta, exact.energy, "o", color=color, mfc="white", ms=4)
            left.axhline(exact.lowest_level.iloc[0], color=color, ls="--", lw=0.8)
            points = main_runs[main_runs.U == U]
            error = (points.error**2 + points.reference_error**2) ** 0.5
            right.errorbar(points.beta, points.deviation, error, fmt="o-", ms=4, color=color)
        left.plot([], [], "o", color="gray", mfc="white", ms=4, label="Lanczos")
        left.plot([], [], "--", color="gray", lw=0.8, label="ground state")
        right.axhline(0, color="gray", lw=0.8)
        left.set(xlabel=r"$\beta$", ylabel="total energy")
        right.set(xlabel=r"$\beta$", ylabel="energy minus Lanczos")
        left.legend()
        ng.plotting.savefig(fig, HERE / "fig1c_cooling.pdf", webp=ASSETS / "cooling.webp")


if __name__ == "__main__":
    main()

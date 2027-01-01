"""Draw the string tension and the quenches next to the published curves: python plot.py data figure.pdf

With small.pdf or maps.pdf as the last argument it draws Fig. 8 or Fig. 14 of the paper.
"""

import sys
from pathlib import Path

import gaussianx as ng
import matplotlib.pyplot as plt
import numpy as np
from gaussianx import experiment as ex

HERE = Path(__file__).parent


def main(data: Path, output: Path) -> None:
    states, static = ex.read_rows(data / "ground_states.csv"), ex.read_rows(HERE / "published_static.csv")
    curves = ex.read_rows(HERE / "published.csv")

    def tension(name, low, high):
        ours = {}
        for r in states:
            if low <= float(r["g2"]) <= high:
                ours.setdefault(float(r["g2"]), []).append(float(r[name]))
        theirs = [(float(r["g2"]), float(r["value"])) for r in static if r["quantity"] == name]
        return ours, [p for p in theirs if low <= p[0] <= high]

    def compare(axis, run, column, label, color):
        theirs = [(float(r["t"]), float(r["value"])) for r in curves if (r["run"], r["quantity"]) == (run, column)]
        axis.plot(*zip(*theirs, strict=True), "--", color="k", lw=0.9, zorder=3)
        ours = ex.read_rows(data / f"{run}.csv")
        axis.plot(*([float(r[k]) for r in ours] for k in ("t", column)), color=color, lw=1.6, label=label)

    with ng.plotting.style():
        figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.0, 5.2), layout="constrained")
        for name, low, high, label, color in (
            ("sigma_loops", 0.3, 1.4, "Wilson loops", "C0"),
            ("sigma_potential", 1.5, 4.0, "static potential", "C1"),
        ):
            ours, theirs = tension(name, low, high)
            g2 = sorted(ours)
            mean = np.array([np.mean(ours[g]) for g in g2])
            reach = [
                [m - min(ours[g]) for g, m in zip(g2, mean, strict=True)],
                [max(ours[g]) - m for g, m in zip(g2, mean, strict=True)],
            ]
            a.errorbar(g2, mean, reach, fmt="o", ms=3, color=color, label=label)
            a.plot(
                *zip(*theirs, strict=True),
                "s",
                mfc="none",
                mec="k",
                ms=5,
                mew=0.7,
                label="published" if low < 1 else None,
            )
        g2 = np.linspace(0.7, 4, 50)
        a.plot(g2, g2 / 2, color="0.6", lw=0.8, zorder=0, label="$g^2/2$")
        a.set(yscale="log", xlabel="$g^2$", ylabel="string tension", title="ground states")
        a.legend(loc="lower right")

        compare(b, "weak_12", "W1", "12×12, $g^2$ from 0.8 to 0.5", "C0")
        compare(b, "weaker_20", "W1", "20×20, $g^2$ from 0.6 to 0.3", "C1")
        b.plot([], [], "k--", lw=0.9, label="published")
        b.set(xlabel="$t$", ylabel="Wilson loop 1×1", title="quenches without charges", ylim=(0.5, 1.0))
        b.legend(loc="upper right")
        for axis, column, label in ((c, "E1_2_4", "electric field on the string"), (d, "W1", "Wilson loop 1×1")):
            compare(axis, "string", column, "8×8, two charges", "C0")
            axis.plot([], [], "k--", lw=0.9, label="published")
            axis.set(xlabel="$t$", ylabel=label, title="$g^2$ from 4 to 0.5")
            axis.legend()
        c.set_xlim(0, 1)
        ng.plotting.savefig(figure, output, webp=output.with_suffix(".webp"))


def small(data: Path, output: Path) -> None:
    """Fig. 8: energy per plaquette on 3x3 with the energy of Z3, and the variance of the electric field."""
    rows, published = ex.read_rows(data / "small.csv"), ex.read_rows(HERE / "published_small.csv")
    with ng.plotting.style():
        figure, axis = plt.subplots(figsize=(4.2, 2.8), layout="constrained")
        inset = axis.inset_axes([0.52, 0.64, 0.45, 0.3])
        for a, name, marker, label, color in (
            (axis, "energy", "o", "variational", "C0"),
            (axis, "energy_z3", "P", r"exact, $\mathbb{Z}_3$", "C1"),
            (inset, "variance", "o", None, "C0"),
        ):
            theirs = [(float(r["g2"]), float(r["value"])) for r in published if r["quantity"] == name]
            a.plot(*([float(r[k]) for r in rows] for k in ("g2", name)), marker, ms=3, color=color, label=label)
            a.plot(*zip(*theirs, strict=True), "s", mfc="none", mec="k", ms=5, mew=0.5)
        axis.plot([], [], "s", mfc="none", mec="k", ms=5, mew=0.5, label="published")
        axis.set(xlabel="$g^2$", ylabel="$E/L^2$")
        inset.set(xlabel="$g^2$", ylabel="Var($E$)")
        axis.legend(loc="lower center")
        ng.plotting.savefig(figure, output, webp=output.with_suffix(".webp"))


def maps(data: Path, output: Path) -> None:
    """Fig. 14: the field on every link at three times after the quench with charges, ours above the published one."""
    ours, theirs = ex.read_rows(data / "string_maps.csv"), ex.read_rows(HERE / "published_maps.csv")
    norm = plt.Normalize(-1, 1)
    with ng.plotting.style():
        figure, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), layout="constrained", sharex=True, sharey=True)
        for row, rows, name in ((axes[0], ours, "this record"), (axes[1], theirs, "published")):
            for axis, t in zip(row, (0.0, 0.2, 2.0), strict=True):
                for r in rows:
                    if abs(float(r["t"]) - t) > 1e-6:
                        continue
                    x, y = int(r["x1"]), int(r["x2"])
                    across = r["direction"] == "0"
                    ends = ((x + 0.12, x + 0.88), (y, y)) if across else ((x, x), (y + 0.12, y + 0.88))
                    color = plt.get_cmap("RdBu")(norm(float(r["E"])))
                    axis.plot(*ends, color="0.5", lw=4.2, solid_capstyle="round", snap=False)
                    axis.plot(*ends, color=color, lw=3.2, solid_capstyle="round", snap=False)
                axis.plot(2, 4, "o", color="tab:blue", ms=5, zorder=4)
                axis.plot(6, 4, "o", color="tab:red", ms=5, zorder=4)
                axis.set(aspect="equal", xticks=range(8), yticks=range(8), title=f"$t={t:.2f}$, {name}")
                axis.grid(False)
        figure.colorbar(plt.cm.ScalarMappable(norm, "RdBu"), ax=axes, shrink=0.8, label="electric field")
        ng.plotting.savefig(figure, output, webp=output.with_suffix(".webp"))


if __name__ == "__main__":
    folder, name = Path(sys.argv[1]), Path(sys.argv[2])
    {"small.pdf": small, "maps.pdf": maps}.get(name.name, main)(folder, name)

"""Draw the errors of `data/results.csv`: python plot.py data figure.pdf"""

import sys
from pathlib import Path

import gaussianx as ng
import matplotlib.pyplot as plt
import numpy as np
from gaussianx import experiment as ex

HERE = Path(__file__).parent
STATES = {
    "slater": ("analytic: determinant, linear polaron", "s"),
    "polaron": ("neural polaron, phonons traced", "^"),
    "flow": ("normalizing flow", "D"),
    "backflow": ("backflow of the coordinates", "o"),
}


def main(data: Path, output: Path) -> None:
    rows = ex.read_rows(data / "results.csv")
    exact = {(r["model"], r["sites"], r["omega"], r["g"]): float(r["energy"]) for r in ex.read_rows(HERE / "exact.csv")}

    def lowest(state, **point):
        """Energy and error of the lowest seed. Runs without a path are used only if there is no other."""
        found = [r for r in rows if r["state"] == state and point.items() <= r.items()]
        found = [r for r in found if r["path"] not in ("", "[]")] or found
        best = min(found, key=lambda r: float(r["energy"]))
        return float(best["energy"]), float(best["energy_error"] or 0)

    with ng.plotting.style():
        figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
        sizes = np.array([4, 6, 8, 16])
        ring = {k: np.array([lowest(k, model="ring", sites=str(n)) for n in sizes]).T / sizes for k in STATES}
        lines = [(*ring[state], *style) for state, style in STATES.items()]
        published = [r for r in ex.read_rows(HERE / "published.csv") if r["state"] == "GFMC"]
        energy, error = ([float(r[k]) for r in published] for k in ("energy_per_site", "error"))
        lines.append((np.array(energy), np.array(error), "Green's function Monte Carlo", "x"))
        base = ring["backflow"][0]
        for energy, error, label, marker in lines:
            above, error = 100 * (1 - energy / base), 100 * error / abs(base)
            left.errorbar(sizes, above, error, fmt=marker, ms=4, capsize=2, label=label)
        left.set(xlabel="sites", ylabel="energy above backflow (%)", ylim=(-0.4, 3.4))
        left.set(title=r"half-filled ring, $\omega=1$, $g=1.5$")
        left.legend(fontsize=6, loc="upper left")

        couplings = ("1", "1.25", "1.4", "1.5")
        for state, label, marker in (("gaussian", "analytic: Gaussian phonons", "s"), ("backflow", "backflow", "o")):
            points = [dict(model="one", sites="6", omega="0.5", g=g) for g in couplings]
            found = [(*lowest(state, **p), exact[tuple(p.values())]) for p in points]
            relative, error = np.array([(e - x, d) for e, d, x in found]).T / np.abs([x for *_, x in found])
            right.errorbar([float(g) for g in couplings], relative, error, fmt=f"{marker}-", ms=4, lw=0.8, label=label)
        right.set(xlabel="$g$", ylabel="relative error of the energy", yscale="log")
        right.set(title=r"one electron, 6 sites, $\omega=0.5$")
        right.legend()
        ng.plotting.savefig(figure, output, webp=output.with_suffix(".webp"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

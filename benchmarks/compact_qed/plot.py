"""Draw `data/results.csv` next to the published values: python plot.py data figure.pdf"""

import sys
from pathlib import Path

import gaussianx as ng
import matplotlib.pyplot as plt
from gaussianx import experiment as ex


def main(data: Path, output: Path) -> None:
    published, rows = ex.read_rows(Path(__file__).parent / "published.csv"), ex.read_rows(data / "results.csv")

    def reference(name):
        points = [(float(r["g2"]), float(r["value"])) for r in published if r["quantity"] == name]
        return zip(*points, strict=True)

    def ours(model, maps, observable):
        kind = {"model": model, "L": "8", "maps": str(maps), "backflow": "False"}
        points = [r for r in rows if kind.items() <= r.items()]
        return [[float(r[k]) for r in points] for k in ("g2", observable, f"{observable}_error")]

    with ng.plotting.style():
        figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
        periodic = dict(zip(*reference("pure_gauge_periodic_gaussian"), strict=True))
        g2, value = reference("pure_gauge")
        relative = [100 * (v / periodic[g] - 1) for g, v in zip(g2, value, strict=True)]
        left.plot(g2, relative, "s", mfc="none", ms=3.5, label="Bender et al. 2023")
        for maps, label, marker in ((False, "this package", "o"), (True, "with equivariant maps", "D")):
            g2, value, error = ours("pure_gauge", maps, "energy")
            relative = [100 * (v / periodic[g] - 1) for g, v in zip(g2, value, strict=True)]
            left.errorbar(
                g2, relative, [100 * e / v for e, v in zip(error, value, strict=True)], fmt=marker, ms=3, label=label
            )
        left.axhline(0, color="0.5", lw=0.8, zorder=0)
        left.set(xlabel="$g^2$", ylabel="energy above periodic Gaussians (%)", title="no fermions, 8×8")
        left.legend(loc="lower right")

        g2, value = reference("determinantal_monte_carlo")
        right.plot(g2, value, "k-", lw=1, label="determinantal Monte Carlo")
        g2, value = reference("two_flavors")
        right.plot([2 * g for g in g2], value, "s", mfc="none", ms=3.5, label="Bender et al. 2023, $g^2$ doubled")
        for maps, label, marker in ((False, "this package", "o"), (True, "with equivariant maps", "D")):
            right.errorbar(*ours("two_flavors", maps, "cos"), fmt=marker, ms=3, label=label)
        right.set(xlabel="$g^2$", ylabel=r"$\langle\cos\theta_p\rangle$", title="two species of fermions, 8×8")
        right.legend(loc="lower right")
        ng.plotting.savefig(figure, output, webp=output.with_suffix(".webp"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

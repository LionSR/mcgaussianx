"""Draw the flux of the two branches and the chiral condensate next to the released values: python plot.py figure.pdf"""

import sys
from pathlib import Path

import gaussianx as ng
import matplotlib.pyplot as plt
from gaussianx import experiment as ex

HERE = Path(__file__).parent


def main(output: Path) -> None:
    released, line, flux = (ex.read_rows(HERE / f"{n}.csv") for n in ("published_phase", "phase_line", "phase_flux"))

    def pick(rows, x, y, **where):
        chosen = [r for r in rows if all(float(r[k]) == v for k, v in where.items())]
        return zip(*sorted((float(r[x]), float(r[y])) for r in chosen), strict=True)

    with ng.plotting.style():
        figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), layout="constrained")
        for axis, g2 in zip(axes, (0.2, 0.5), strict=False):
            for start, marker, name in ((1, "^", "+1"), (-1, "v", "−1")):
                theirs = [r for r in released if r["scan"] == "flux"]
                axis.plot(
                    *pick(theirs, "lam", "value", L=6, g2=g2, start=start), marker + "--", mfc="none", color="0.5"
                )
                axis.plot(*pick(flux, "lam", "cos", L=6, g2=g2, start=start), marker + "-", label=f"from {name}")
            axis.plot([], [], "--", color="0.5", label="released")
            axis.set(
                xlabel=r"$\lambda$", ylabel=r"$\langle\cos B_p\rangle$", title=f"6×6, $g^2={g2}$", ylim=(-0.85, 1.1)
            )
        axes[1].legend(loc="upper left")
        theirs = [r for r in released if r["quantity"] == "chiral"]
        # The released point at 4×4 and g2 = 20 belongs to other parameters than its labels.
        for L, marker in ((4, "o"), (6, "s"), (8, "D")):
            axes[2].plot(
                *pick([r for r in theirs if (r["L"], r["g2"]) != ("4", "20")], "g2", "value", L=L),
                marker + "--",
                mfc="none",
                color=f"{0.75 - L / 12:.2f}",
            )
            axes[2].plot(
                *pick([r for r in line if float(r["chiral_rhat"]) < 1.1], "g2", "chiral", L=L),
                marker + "-",
                label=f"{L}×{L}",
            )
        axes[2].set(xscale="log", xlabel="$g^2$", ylabel="chiral condensate", title=r"$\lambda=4/g^2$")
        axes[2].legend(loc="lower left")
        ng.plotting.savefig(figure, output, webp=output.with_suffix(".webp"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

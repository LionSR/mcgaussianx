"""Figs. 1 to 4 of arXiv:1605.01390 with the places, limits, colors and symbols of the published panels."""

import numpy as np
from gaussianx import plotting
from matplotlib.patches import Rectangle

BLUE, SKY, GREEN, GOLD, RED = "#4575b4", "#91bfdb", "#6ac4a4", "#ba9533", "#d73027"
NAVY = "#0b3563"
AREAS = {"FG": "#ff9d9d", "WL": "#cdf7cd", "AI": "#96d6d6", "MI": "#f0f4fd", "CDW": "#ffd5b3"}
LARGE = {16: (BLUE, "o"), 24: (SKY, "D"), 32: (GREEN, "p"), 48: (GOLD, "o")}
SMALL = {8: (BLUE, "o"), 12: (SKY, "D"), 16: (GREEN, "p")}
TEMPERATURES = {0.15: (BLUE, "o"), 0.2: (SKY, "D"), 0.25: (GREEN, "p"), 0.5: (GOLD, "o"), 2.0: (RED, "D")}


def letter(ax, x: float, y: float, text: str, **settings) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, weight="bold", ha="center", va="center", **settings)


def fill(color: str) -> str:
    """Filled symbols, except for the two last colors."""
    return "white" if color in (GOLD, RED) else color


def draw_regions(ax, lines, finite: bool) -> None:
    """Regions of the phase diagram. Weak localization and the first-order transition exist on finite lattices only."""
    transition, mott, border = (lines[lines["line"] == name] for name in ("transition", "Mott", "localization"))
    T = np.geomspace(0.01, 100, 400)
    ax.set_facecolor(AREAS["MI"])
    ax.fill_betweenx(T, 0, np.interp(T, mott["T"], mott["U"]), color=AREAS["AI"], lw=0)
    if finite:
        ax.fill_betweenx(T, 0, np.interp(T, border["T"], border["U"]), color=AREAS["WL"], lw=0)
    ax.axvspan(0, 0.3, color=AREAS["FG"], lw=0)
    U, T = [0, *transition["U"]], [0, *transition["T"]]
    ax.fill_between(U, T, color=AREAS["CDW"], lw=0)
    ax.plot(mott["U"], mott["T"], "k-", lw=0.9)
    shown = mott[mott["T"].between(*ax.get_ylim())]
    symbols = {"mfc": "white", "mew": 0.6, "clip_on": False, "zorder": 3}
    ax.plot(shown["U"], shown["T"], "kv", ms=3.8 if finite else 2.6, **symbols)
    if ax.get_yscale() == "linear":
        weak = 1 + sum(transition["U"] <= 3)
        ax.plot(U[:weak], T[:weak], "k--" if finite else "k-", lw=1)
        ax.plot(U[weak - 1 :], T[weak - 1 :], "k-", lw=1)
        ax.plot(U, T, "ko", ms=4.2 if finite else 2.6, **symbols)


def draw_fig1(lines):
    page = (0, 0, 329, 245)
    fig = plotting.page_figure(page)
    wide = {"xlim": (0, 20), "xticks": range(0, 21, 5)}
    marks = [0, 0.1, 0.2, 0.3]
    low = plotting.framed_axes(fig, (38.35, 56.65, 320.1, 218.25), page, ylim=(0, 0.35), yticks=marks, **wide)
    high = plotting.framed_axes(fig, (38.35, 7.45, 320.1, 56.65), page, yscale="log", ylim=(0.515, 100), **wide)
    small = plotting.framed_axes(fig, (188.25, 67, 309.3, 160.5), page, ylim=(0, 0.35), yticks=marks, **wide)
    for ax in (low, high, small):
        draw_regions(ax, lines, finite=ax is not small)
        ax.set(xlim=(0, 20))
    low.set(xlabel="$U$", ylabel="$T$")
    high.set(yticks=[1, 10, 100], yticklabels=["1", "10", "100"], xticklabels=[])
    small.set(xticklabels=[], yticklabels=[])
    names = [(low, "FG", 0.08, 0.565), (low, "CDW", 0.24, 0.195), (high, "WL", 0.12, 0.5), (high, "AI", 0.29, 0.5)]
    names += [(high, "MI", 0.62, 0.5), (small, "AI", 0.14, 0.6), (small, "CDW", 0.33, 0.2), (small, "MI", 0.62, 0.68)]
    names += [(small, "FG", 0.11, 0.86)]
    for ax, name, x, y in names:
        ax.text(x, y, name, transform=ax.transAxes, ha="center", va="center", fontsize=7 if ax is small else 11)
    for ax, T in ((low, 0.23), (small, 0.27)):
        ax.annotate("", (0.15, T), (2, T), arrowprops={"arrowstyle": "->", "lw": 0.8})
    low.text(0.98, 0.06, "finite lattice", transform=low.transAxes, ha="right", fontsize=8)
    small.text(0.97, 0.88, "infinite lattice", transform=small.transAxes, ha="right", fontsize=7)
    letter(high, 0.03, 0.8, "a")
    letter(small, 0.94, 0.3, "b")
    return fig


def draw_fig2(spectra, localization, levels):
    page = (0, 0, 560, 367)
    fig = plotting.page_figure(page, width=6.3)
    edges = 24.75, 133.9, 242.85, 346.35
    rows = [  # U, name of the region, largest density, limits and marks of the inverse participation ratio
        (1.0, "WL", 2.97, (0.01, 0.2), [0.1, 0.2]),
        (3.5, "AI", 2.971, (0, 1.536), [0, 0.4, 0.8, 1.2]),
        (6.0, "MI", 2.972, (0, 1.851), [0, 0.4, 0.8, 1.2, 1.6]),
    ]
    omega = {"xlim": (-6, 6), "xticks": range(-4, 7, 2)}
    for i, (U, region, top, limits, marks) in enumerate(rows):
        left = plotting.framed_axes(
            fig, (26.9, edges[i], 146.5, edges[i + 1]), page, ylim=(0, top), yticks=[0, 1, 2], **omega
        )
        right = plotting.framed_axes(
            fig, (146.5, edges[i], 266.05, edges[i + 1]), page, ylim=limits, yticks=marks, **omega
        )
        for ax, name in ((left, "dos"), (right, "ipr")):
            curves = spectra[name].sel(U=U)
            for L, (color, marker) in LARGE.items():
                style = {"marker": marker, "ms": 2.2, "mfc": fill(color), "mew": 0.5, "markevery": 14}
                ax.plot(curves["omega"], 10 * curves.sel(L=L), color=color, lw=0.6, label=f"$V={L}^2$", **style)
            ax.text(0.5, 0.9, region, transform=ax.transAxes, ha="center", va="center", color=NAVY, weight="bold")
            if i < 2:
                ax.set_xticklabels([])
        left.set_ylabel(r"$10\,\mathrm{DOS}(\omega)$", labelpad=1)
        right.yaxis.tick_right()
        right.yaxis.set_label_position("right")
        right.set_ylabel(r"$10\,\mathrm{IPR}(\omega)$", labelpad=2)
        right.text(0.04, 0.82, f"$U={U}$" + "\n$T=0.15$" * (i == 0), transform=right.transAxes, fontsize=7, va="center")
        letter(left, 0.06, 0.9, "abc"[i])
        letter(right, 0.94, 0.9, "def"[i])
        if i == 0:
            left.legend(loc="upper right", fontsize=5, handlelength=1, borderpad=0.1, labelspacing=0.1)
    for ax in fig.axes[-2:]:
        ax.set_xlabel(r"$\omega$", labelpad=1)

    upper = plotting.framed_axes(fig, (317.9, 24.75, 513.6, 183.65), page, xlim=(1, 5), ylim=(2**-9.967, 2**-2.32))
    lower = plotting.framed_axes(fig, (317.9, 187.4, 513.6, 346.4), page, xlim=(1, 8), ylim=(10**-6.977, 10**-1.72))
    for T, (color, marker) in TEMPERATURES.items():
        style = {"color": color, "marker": marker, "ms": 2.6, "mfc": fill(color), "mew": 0.6}
        for L, points in localization[localization["T"] == T].groupby("L"):
            ends = L in (16, 48)
            line = {"lw": 0.7, "ls": "-" if T in (0.15, 2.0) else ":"} if ends else {"ls": ""}
            upper.plot(points["U"], points["ipr"], **style, **line)
        points = levels[(levels["T"] == T) & (levels["dos"] > 0)]
        lower.plot(points["U"], points["dos"], lw=0.7, label=f"$T={T}$", **style)
    upper.set_yscale("log", base=2)
    lower.set_yscale("log")
    for ax, label in ((upper, r"$\mathrm{IPR}(\omega=0)$"), (lower, r"$\mathrm{DOS}(\omega=0)$")):
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel(label, labelpad=2)
    upper.set(xticks=range(1, 6), yticks=[2.0**-k for k in range(3, 10)])
    upper.xaxis.tick_top()
    lower.set(xticks=[1, 3, 5, 7], yticks=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6], xlabel="$U$")
    lower.legend(loc="lower left", fontsize=6, borderpad=0.2, labelspacing=0.2)
    for ax, name, x, y in ((upper, "WL", 0.1, 0.77), (upper, "AI", 0.78, 0.56), (lower, "WL", 0.1, 0.85)):
        ax.text(x, y, name, transform=ax.transAxes, ha="center", color=NAVY, weight="bold")
    for name, x, y in (("AI", 0.63, 0.88), ("MI", 0.92, 0.58)):
        lower.text(x, y, name, transform=lower.transAxes, ha="center", color=NAVY, weight="bold")
    first = localization[(localization["U"] == 1) & (localization["T"] == 0.15)].set_index("L")["ipr"]
    for L, height in first.items():
        note = {"arrowprops": {"arrowstyle": "->", "lw": 0.6}, "fontsize": 7, "va": "center"}
        upper.annotate(f"${L}^{{-2}}$", (1, height), (1.25, height * (1.5 if L < 32 else 0.8)), **note)
    letter(upper, 0.05, 0.93, "g")
    letter(lower, 0.92, 0.9, "h")
    return fig


def draw_fig3(conductivity, weights):
    page = (0, 0, 479, 193)
    fig = plotting.page_figure(page, width=6.3)
    frames = {  # U, frame, largest frequency and value, marks of the vertical axis
        "a": (1.0, (53.25, 6.9, 152.95, 79.2), 8, 1.995, [0, 0.5, 1.5]),
        "b": (1.0, (155.3, 6.9, 285.4, 79.2), 0.0299, 1.527, [0, 0.5, 1, 1.5]),
        "c": (5.2, (53.25, 86, 152.95, 167.25), 8, 0.1412, [0, 0.05, 0.1]),
        "d": (5.2, (155.3, 86, 285.4, 167.25), 0.0299, 5.845e-3, [0, 0.002, 0.004]),
    }
    for name, (U, frame, last, top, marks) in frames.items():
        ax = plotting.framed_axes(fig, frame, page, xlim=(0, last), ylim=(0, top), yticks=marks)
        for L, (color, _) in LARGE.items():
            curve = conductivity["sigma"].sel(U=U, L=L)
            ax.plot(curve["omega"], curve, color=color, lw=1, label=f"${L}^2$")
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter("{x:g}")
        ax.set_xticks([0, 5] if last == 8 else [0.01, 0.02])
        if name in "bd":
            ax.yaxis.tick_right()
        else:
            ax.set_ylabel(r"$\sigma'(\omega)$", labelpad=2)
            ax.text(0.5, 0.78, f"$U={U}$\n$T=0.5$", transform=ax.transAxes, fontsize=7, va="center")
            region = "WL" if U == 1 else "AI"
            ax.text(0.9, 0.6, region, transform=ax.transAxes, ha="center", color=NAVY, weight="bold", fontsize=8)
        if name in "ab":
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$\omega$", labelpad=1)
        if name == "b":
            ax.legend(loc="lower right", fontsize=6, handlelength=1.2, borderpad=0.2, labelspacing=0.1)
        letter(ax, 0.08, 0.88, name)

    hopping = weights[weights["L"] == 24].sort_values("T")
    ax = plotting.framed_axes(fig, (333.9, 6.9, 427.8, 100.9), page, xlim=(0, 5), xticks=range(6))
    symbols = {"color": "#29916b", "ms": 4.5, "clip_on": False, "zorder": 3}
    ax.semilogy(1 / hopping["T"], hopping["sigma"], "p", label="$U=5.2$", **symbols)
    slope, start = np.polyfit(1 / hopping["T"], np.log(hopping["sigma"]), 1)
    x = np.linspace(0, 5, 2)
    ax.semilogy(x, np.exp(start + slope * x), ":", color="#29916b", lw=1, label=f"$e^{{{slope:.2f}/T}}$")
    ax.set(ylim=(10**-4.42, 10**-1.503), xlabel="$1/T$")
    ax.set_ylabel(r"$\sigma'(\omega=0.01)$", labelpad=2)
    ax.legend(loc="upper right", fontsize=6, borderpad=0.2, labelspacing=0.2)
    letter(ax, 0.1, 0.1, "e")
    drude = weights[weights["L"] == 16].sort_values("U")
    last = plotting.framed_axes(fig, (333.9, 125, 427.8, 167.3), page, xlim=(0, 5), xticks=range(6), ylim=(0, 1.2726))
    last.plot(drude["U"], drude["drude"], "o", color=BLUE, ms=2.6, clip_on=False, zorder=3)
    last.axvspan(0, 0.12, color=AREAS["FG"], lw=0)
    last.set(yticks=[0, 0.5, 1], xlabel="$U$")
    last.text(0.6, 0.65, "$T=0.5$", transform=last.transAxes, fontsize=7)
    last.set_ylabel("$D$", labelpad=2)
    for axes in (ax, last):
        axes.yaxis.tick_right()
        axes.yaxis.set_label_position("right")
    letter(last, 0.15, 0.25, "f")
    return fig


def draw_fig4(ordering, energies, lines):
    page = (0, 0, 491, 221)
    fig = plotting.page_figure(page, width=6.3)
    wide = {"xlim": (0.1, 0.2), "xticks": [0.1, 0.15, 0.2]}
    zoom = (0.12, 0.132), (0.556, 0.66)
    heat = plotting.framed_axes(fig, (40.85, 7.5, 154.7, 103.2), page, ylim=(0, 2), yticks=[0, 0.5, 1, 1.5, 2], **wide)
    order = plotting.framed_axes(fig, (40.85, 103.2, 154.7, 190.3), page, ylim=(0, 4.089), yticks=range(4), **wide)
    binder = plotting.framed_axes(fig, (154.75, 7.5, 282.5, 190.3), page, xlim=(0.1, 0.18), ylim=(0, 2 / 3))
    small = plotting.framed_axes(fig, (184.6, 122.35, 228.9, 182.1), page, xlim=zoom[0], ylim=zoom[1])
    T_c = lines[(lines["line"] == "transition") & (lines["U"] == 6)]["T"].item()
    panels = [(heat, "heat"), (order, "susceptibility"), (binder, "binder"), (small, "binder")]
    for L, (color, marker) in SMALL.items():
        points = ordering[ordering["L"] == L]
        style = {"color": color, "marker": marker, "ms": 2, "lw": 0.6, "elinewidth": 0.6, "capsize": 1.5, "mew": 0.6}
        for ax, name in panels:
            shown = points[points["T"].between(0.1199, 0.1321)] if ax is small else points
            ax.errorbar(shown["T"], shown[name], shown[f"{name}_error"], label=f"${L}^2$", **style)
    for ax, _ in panels:
        ax.axvline(T_c, color="k", ls=(0, (1, 2)), lw=0.7)
    binder.add_patch(Rectangle((zoom[0][0], zoom[1][0]), np.ptp(zoom[0]), np.ptp(zoom[1]), fill=False, lw=0.8))
    for ax, _ in panels:
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter("{x:g}")
    heat.set(ylabel="$C_V$", xticklabels=[])
    order.set(ylabel=r"$\chi_\pi$", xlabel="$T$")
    binder.set(xticks=[0.14, 0.18], yticks=[0, 1 / 3, 2 / 3], yticklabels=["0", "1/3", "2/3"], xlabel="$T$")
    binder.yaxis.tick_right()
    binder.yaxis.set_label_position("right")
    binder.set_ylabel(r"$B_\pi$", labelpad=1)
    small.set(xticks=[0.12, 0.132], yticks=[0.56, 0.6, 0.64])
    small.xaxis.tick_top()
    small.tick_params(labelsize=6.5)
    heat.legend(loc="upper right", fontsize=6, borderpad=0.2, labelspacing=0.2)
    heat.text(0.06, 0.12, "$U=6$", transform=heat.transAxes, fontsize=7)
    for ax, name, x, y in ((order, "CDW", 0.13, 0.55), (order, "AI", 0.72, 0.55), (binder, "CDW", 0.17, 0.7)):
        ax.text(x, y, name, transform=ax.transAxes, ha="center", color=NAVY, weight="bold", fontsize=8)
    binder.text(0.82, 0.7, "AI", transform=binder.transAxes, ha="center", color=NAVY, weight="bold", fontsize=8)

    last = plotting.framed_axes(fig, (312.4, 7.5, 447.1, 190.3), page, xlim=(-0.955, -0.937), ylim=(0, 300))
    for (L, histogram), color, marker in zip(energies.groupby("L"), (SKY, GREEN, GOLD), "Dpo", strict=True):
        style = {"marker": marker, "ms": 3, "mfc": fill(color), "mew": 0.7}
        last.plot(histogram["energy"], histogram["density"], color=color, lw=0.8, label=f"${L}^2$", **style)
    last.set(xticks=[-0.95, -0.94], xlabel="$E/V$")
    last.yaxis.tick_right()
    last.yaxis.set_label_position("right")
    last.set_ylabel("$P(E/V)$", labelpad=1)
    last.text(0.04, 0.9, "$T=0.0274$\n$U=0.5$", transform=last.transAxes, fontsize=7, va="center")
    last.legend(loc="upper right", fontsize=6, borderpad=0.2, labelspacing=0.2)
    for ax, name, x, y in ((heat, "a", 0.08, 0.88), (order, "b", 0.08, 0.88), (binder, "c", 0.93, 0.93)):
        letter(ax, x, y, name)
    letter(small, 0.14, 0.2, "d")
    letter(last, 0.08, 0.12, "e")
    return fig


FIGURES = {
    "fig1": (draw_fig1, "fig1_lines.csv"),
    "fig2": (draw_fig2, "fig2_spectra.nc", "fig2_ipr.csv", "fig2_levels.csv"),
    "fig3": (draw_fig3, "fig3_conductivity.nc", "fig3_weights.csv"),
    "fig4": (draw_fig4, "fig4_ordering.csv", "fig4_energies.csv", "fig1_lines.csv"),
}

r"""Quenches of compact QED without fermions with complex periodic Gaussian states, arXiv:2006.10038, Figs. 9 to 13.

python quenches.py run weak_8              # one quench, see QUENCHES; seconds to minutes on a CPU
python quenches.py exact                   # 3x3 lattice with truncated electric fields, by sparse matrices
python quenches.py published <directory>   # read the curves of the paper from its arXiv source
python quenches.py compare                 # largest differences from the published curves
"""

import argparse
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx import experiment as ex
from gaussianx.dynamics import diffeqsolve

from mcgaussianx.gauge import Heights, PeriodicGaussian, PlaquetteModes, Windings, split_field

HERE = Path(__file__).parent
# Name: lattice size, coupling before and after, last time, largest loop, distance of the charges.
QUENCHES = {
    "exact_3": (3, 2.5, 4.0, 4.0, 1, 0),
    **{f"weak_{L}": (L, 0.8, 0.5, 7.0, 1, 0) for L in (8, 10, 12)},
    **{f"weaker_{L}": (L, 0.6, 0.3, 12.0, 1, 0) for L in (16, 18, 20)},
    "weak_to_strong": (8, 0.5, 4.0, 0.8, 4, 0),
    "string": (8, 4.0, 0.5, 6.0, 1, 4),
}


def string(L: int, distance: int) -> tuple[np.ndarray, np.ndarray]:
    """Offsets and Coulomb field of charges at (2, 4) and (2 + distance, 4)."""
    electric = np.zeros((2, L, L))
    if distance:
        electric[0, 2 : 2 + distance, 4] = 1
    return split_field(electric)


def pair_weight(state: PeriodicGaussian) -> float:
    """Total weight of the windings with one pair, relative to none."""
    delta = jnp.zeros(state.modes.shape).at[0, 0].set(1.0)
    single = jax.vmap(lambda n: state.modes.power(delta - jnp.roll(delta, n, (0, 1))) @ state.q)
    rows = jnp.stack(jnp.meshgrid(*map(jnp.arange, state.modes.shape), indexing="ij"), -1).reshape(-1, 2)[1:]
    return float(np.prod(state.modes.shape) * jnp.sum(jnp.exp(-jnp.pi * single(rows))))


def configurations(state: PeriodicGaussian, key: jax.Array, size: int, strict: float = 1.0):
    """A short list of windings if larger numbers of pairs are rare enough, and otherwise heights, and their check.

    With the weight Z of one pair, leaving out the next order changes a plaquette by about Z^2 / V or Z^3 / V.
    """
    shape, charged = state.modes.shape, bool(jnp.any(state.epsilon != 0))
    volume, pairs = np.prod(shape), pair_weight(state)
    if pairs < 0.1:
        return Windings.enumerate(shape, 1, translations=not charged), always
    if pairs < 0.15 and volume <= 100 and not charged:
        return Windings.enumerate(shape, 2), always
    if volume <= 9:
        return _box(shape), always
    if volume <= 64:
        # At strong coupling excited heights are rare, and a sample would miss most momenta of the metric.
        # Next to a string between charges, whole columns of heights matter too. The list does not contain them, and
        # minimizing the energy of the list alone would make them likely.
        if not charged:
            c = Heights.enumerate(shape, 3)
            if highest_order(c, state) < LIMITS[highest_order] / strict / 2:
                return c, highest_order
        sample = Heights.sample(state, key, chains=512, draws=size // 512)
        order = jnp.sum(jnp.abs(sample.m - jnp.median(sample.m, axis=(1, 2), keepdims=True)), (1, 2))
        # The list helps as long as a good part of the weight is inside it.
        if jnp.mean(order <= 3) > 0.05:
            return Heights.enumerate(shape, 3, translations=False).extended(state, sample), lost_rest
        return sample, lost_samples
    return Heights.sample(state, key, chains=512, draws=size // 512), lost_samples


def _box(shape: tuple[int, int]) -> Heights:
    """All heights between -2 and 2, with the last one zero."""
    free = np.prod(shape) - 1
    m = np.indices((5,) * free).reshape(free, -1).T - 2
    m = np.concatenate((m, np.zeros((len(m), 1), int)), axis=1)
    return Heights(jnp.asarray(m.reshape(-1, *shape), float), jnp.zeros(len(m)))


def highest_order(c, state: PeriodicGaussian) -> jax.Array:
    """Share of a list of heights that comes from its configurations with the most nonzero entries."""
    order = jnp.sum(jnp.abs(c.m), (1, 2))
    return jnp.sum(c.weights(state) * (order == jnp.max(order)))


def lost_samples(c, state: PeriodicGaussian) -> jax.Array:
    """One minus the effective share of a sample that was drawn from another state."""
    return 1 - 1 / (len(c.m) * jnp.sum(c.weights(state) ** 2))


def lost_rest(c, state: PeriodicGaussian) -> jax.Array:
    """The same for the sampled part of an extended list, times the weight of that part."""
    # Heights.extended keeps the list first, and without translations its log_count is zero.
    enumerated = c.log_count == 0
    w = jnp.where(enumerated, 0, c.weights(state))
    share, count = jnp.sum(w), jnp.sum(~enumerated & jnp.isfinite(c.log_count))
    return share - share**3 / jnp.maximum(count * jnp.sum(w**2), 1e-300)


def always(c, state: PeriodicGaussian) -> jax.Array:
    """For lists that `configurations` checks often enough."""
    return jnp.zeros(())


# A list serves as long as its measure of invalidity stays below the limit.
LIMITS = {highest_order: 0.0004, lost_rest: 0.05, lost_samples: 0.1, always: 1.0}


@partial(jax.jit, static_argnames=("check", "steps"))
def relax(state: PeriodicGaussian, c, g2: float, check=always, steps: int = 200):
    """Imaginary time in short Euler steps, which keep gamma real, and the last force.

    The state stops where the list loses its validity.
    """

    def step(gamma, _):
        s = PeriodicGaussian(state.modes, gamma, state.epsilon)
        _, force = s.force(c, g2)
        dt = jnp.minimum(0.4 / (4 * g2 * jnp.max(gamma.real) + 1), 0.3 / jnp.max(jnp.abs(force / gamma.real)))
        valid = check(c, s) < 0.3
        return gamma - jnp.where(valid, dt, 0) * force.real, jnp.max(jnp.abs(force.real / gamma.real))

    gamma, residual = jax.lax.scan(step, state.gamma, None, length=steps)
    return PeriodicGaussian(state.modes, gamma, state.epsilon), residual[-1]


def ground_state(L: int, g2: float, epsilon: np.ndarray, key: jax.Array, size: int, strict: float = 0.02):
    """The state of lowest energy, with new configurations in every round.

    With samples, every round has a few steps only, and the result is the geometric mean of the later rounds,
    whose noise is independent. The last value is their scatter, or the relative force for exact lists.
    """
    modes = PlaquetteModes((L, L))
    weak = np.pi / (g2 * np.sqrt(modes.laplacian))
    strong = np.pi / (2 * np.log(4 * max(g2, 1.2) ** 2))
    state = PeriodicGaussian(modes, jnp.asarray(np.where(g2 > 1.2, strong, weak) + 0j), jnp.asarray(epsilon))
    history = []
    for i, k in enumerate(jax.random.split(key, 60)):
        c, check = configurations(state, k, size, strict)
        exact = check in (always, highest_order)
        state, residual = relax(state, c, g2, always if exact else check, 200 if exact else 25)
        history = [] if exact else [*history, np.log(np.asarray(state.gamma.real))]
        if exact and residual < 1e-6 and i >= 2:
            return state, c, float(residual)
    if exact:
        return state, c, float(residual)
    late = np.array(history[len(history) // 3 :])
    mean = PeriodicGaussian(modes, jnp.asarray(np.exp(late.mean(0)) + 0j), state.epsilon)
    return mean, configurations(mean, key, size, strict)[0], float(late.std(0).max() / np.sqrt(len(late)))


@partial(jax.jit, static_argnames=("loops", "check"))
def evolve(state: PeriodicGaussian, c, g2: float, times: jax.Array, loops: int, tolerance: float, check=always):
    """The parameters at `times`, and what is measured there, with the check of the list last."""

    def rhs(y, t):
        gamma = y[0] + 1j * y[1]
        velocity = -1j * PeriodicGaussian(state.modes, gamma, state.epsilon).force(c, g2)[1]
        return jnp.stack((velocity.real, velocity.imag))

    y0 = jnp.stack((state.gamma.real, state.gamma.imag))
    out = diffeqsolve(rhs, y0, times[0], times[-1], 1e-3, ts=times, rtol=tolerance, atol=tolerance, max_steps=5000)

    def observe(y):
        s = PeriodicGaussian(state.modes, y[0] + 1j * y[1], state.epsilon)
        squares = [jnp.zeros(s.modes.shape).at[:n, :n].set(1.0) for n in range(1, loops + 1)]
        W = jnp.stack([c.loops(s, w) for w in squares])
        return s.energy(c, g2), W[:, 0, 0], jnp.mean(W, axis=(1, 2)), s.electric_field(c), check(c, s)

    return out.ys[:, 0] + 1j * out.ys[:, 1], jax.lax.map(observe, out.ys)


def run(args) -> None:
    L, before, after, end, loops, distance = QUENCHES[args.name]
    epsilon, coulomb = string(L, distance)
    clock = time.perf_counter()
    first, second = jax.random.split(jax.random.key(args.seed))
    state, c, residual = ground_state(L, before, epsilon, first, args.size)
    print(
        f"ground state: {type(c).__name__} {len(c.log_count)}, force {residual:.1e}, {time.perf_counter() - clock:.0f} s",
        flush=True,
    )
    offset = after / 2 * float(np.sum(coulomb**2))
    times = np.linspace(0, end, args.points)
    rows, start = [], 0
    c = None
    while start < len(times) - 1:
        if c is None:
            second, k = jax.random.split(second)
            c, check = configurations(state, k, args.size, args.strict)
        # An invalid list makes the equations stiff, so lists with a check advance by one output time only.
        ahead = times[start] + (times[1] - times[0]) * np.arange((args.span if check is always else 1) + 1)
        gamma, (E, W, mean, field, invalid) = evolve(state, c, after, jnp.asarray(ahead), loops, args.tolerance, check)
        stop = min(start + len(ahead) - 1, len(times) - 1)
        state = PeriodicGaussian(state.modes, gamma[stop - start], state.epsilon)
        final = stop == len(times) - 1
        for i in range(stop - start + final):
            loop = W[i] if distance else mean[i]
            rows.append(
                [
                    times[start + i],
                    float(E[i]) + offset,
                    *map(float, loop),
                    float(field[i, 0, 2, 4 % L] + coulomb[0, 2, 4 % L]),
                    type(c).__name__,
                    len(c.log_count),
                ]
            )
        print(
            f"t {times[stop]:.2f} E {float(E[stop - start]) + offset:.6f} {type(c).__name__} invalid {float(invalid[-1]):.3f} {time.perf_counter() - clock:.0f} s",
            flush=True,
        )
        if check is always or invalid[-1] > LIMITS[check] / args.strict:
            c = None
        start = stop
    names = ["t", "energy", *(f"W{n}" for n in range(1, loops + 1)), "E1_2_4", "sum", "configurations"]
    args.out.mkdir(parents=True, exist_ok=True)
    ex.write_rows(args.out / f"{args.name}.csv", rows, names)


def exact(args) -> None:
    """The quench on 3x3 for Z3, and for U(1) with heights |m| <= cutoff relative to the last plaquette."""
    from scipy.sparse import csr_array, diags_array
    from scipy.sparse.linalg import eigsh, expm_multiply

    L, before, after, end, *_ = QUENCHES["exact_3"]
    free = L * L - 1

    def operators(size: int, cyclic: bool):
        m = np.indices((size,) * free).reshape(free, -1)
        x = np.concatenate((m, np.full((1, m.shape[1]), 0 if cyclic else size // 2))).reshape(L, L, -1)
        fields = [x - np.roll(x, 1, axis) for axis in (0, 1)]
        if cyclic:
            fields = [(e + 1) % 3 - 1 for e in fields]
        electric = sum((e**2).sum((0, 1)) for e in fields) / 2
        column = np.arange(m.shape[1])
        raised = []
        for step in (*np.eye(free, dtype=int), -np.ones(free, int)):  # the last height lowers all others instead
            to = m + step[:, None]
            keep = np.ones(len(column), bool) if cyclic else ((to >= 0) & (to < size)).all(0)
            row = np.ravel_multi_index(to % size, (size,) * free)
            raised.append(csr_array((np.ones(keep.sum()), (row[keep], column[keep])), shape=(len(column),) * 2))
        flux = sum(raised) / (2 * L * L)
        return diags_array(electric), csr_array(flux + flux.T)

    rows, times = [], np.linspace(0, end, 161)
    for name, size, cyclic in (("z3_3", 3, True), ("u1_cutoff1", 3, False), ("u1_cutoff2", 5, False)):
        electric, flux = operators(size, cyclic)
        H = lambda g2, electric=electric, flux=flux: csr_array(g2 * electric - L * L / g2 * flux)
        _, v = eigsh(H(before), k=1, which="SA")
        psi = expm_multiply(-1j * H(after), v[:, 0].astype(complex), start=0, stop=end, num=len(times))
        rows += [[name, t, np.vdot(p, flux @ p).real] for t, p in zip(times, psi, strict=True)]
        print(name, len(electric.diagonal()), rows[-1], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    ex.write_rows(args.out / "exact.csv", rows, ["theory", "t", "W1"])


# Figures of the arXiv source, and what the curve of every color shows.
BLUE, ORANGE, GREEN, RED = (0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16)
FIGURES = {
    "benchmark_quench_Z3_g_2.5-4.0": {BLUE: ("exact_3", "W1"), ORANGE: ("z3_3", "W1")},
    "quench_small_81012": {BLUE: ("weak_8", "W1"), ORANGE: ("weak_10", "W1"), GREEN: ("weak_12", "W1")},
    "quench_small_161820": {BLUE: ("weaker_16", "W1"), ORANGE: ("weaker_18", "W1"), GREEN: ("weaker_20", "W1")},
    "quench_from_weak_to_strong_no_energy": {
        c: ("weak_to_strong", f"W{n}") for n, c in enumerate((BLUE, ORANGE, GREEN, RED), 1)
    },
    "quench_with_wilson_and_elfield_no_energy": {BLUE: ("string", "W1")},
}


def read_page(page) -> tuple[list, list, list]:
    """The words of a page with their centres, and the positions of the tick marks across and along."""
    words = [(w["text"], (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2) for w in page.extract_words()]
    across = [r["x0"] for r in page.lines if r["width"] < 0.1 and r["height"] < 5]
    along = [r["top"] for r in page.lines if r["height"] < 0.1 and r["width"] < 5]
    return words, across, along


def tick_axis(marks: list, labels: list):
    """Calibrate an axis from pairs of label position and value. The tick marks give the exact positions."""
    from gaussianx.experiment.digitize import calibrate

    return calibrate([min(marks, key=lambda m: abs(m - z)) for z, _ in labels], [v for _, v in labels])


def published(args) -> None:
    """Write `published.csv` with the vertices of the published curves, which are vector graphics."""
    import pdfplumber

    rows = []
    for name, curves in FIGURES.items():
        page = pdfplumber.open(args.source / f"{name}.pdf").pages[0]
        frames = [r for r in page.rects if r["x0"] > 5 and r["width"] > 200]
        words, across, along = read_page(page)
        for frame in sorted(frames, key=lambda r: r["top"]):
            left = [(y, float(t)) for t, x, y in words if x < frame["x0"] and x > frame["x0"] - 22 and _number(t, ".")]
            left = [(y, v) for y, v in left if frame["top"] - 4 < y < frame["bottom"] + 4]
            below = [(x, float(t)) for t, x, y in words if _number(t) and y > max(r["bottom"] for r in frames) + 5]
            # The labels only say which tick is which; the tick marks give the positions.
            to_t, to_value = tick_axis(across, below), tick_axis(along, left)
            for c in page.curves:
                inside = frame["top"] <= c["top"] and c["bottom"] <= frame["bottom"]
                if not inside or c["width"] < 0.8 * frame["width"]:
                    continue
                _, (run_, column) = min(
                    curves.items(), key=lambda i: np.abs(np.subtract(i[0], c["stroking_color"])).sum()
                )
                if run_ == "string" and frame["top"] > 50:
                    column = "E1_2_4"
                rows += [[run_, column, float(to_t(x)), float(to_value(y))] for x, y in c["pts"]]
    ex.write_rows(
        HERE / "published.csv",
        [[a, b, f"{t:.5f}", f"{v:.5f}"] for a, b, t, v in rows],
        ["run", "quantity", "t", "value"],
    )


def _number(text: str, need: str = "") -> bool:
    return need in text and text.replace(".", "", 1).isdigit()


def compare(args) -> None:
    """Differences from the published curves, and how well the energy is conserved."""
    rows = ex.read_rows(HERE / "published.csv")
    for key in dict.fromkeys((r["run"], r["quantity"]) for r in rows):
        path = args.data / f"{key[0]}.csv"
        if not path.exists():
            continue
        ours = ex.read_rows(path)
        t, v, E = (np.array([float(r[k]) for r in ours]) for k in ("t", key[1], "energy"))
        theirs = np.array([(float(r["t"]), float(r["value"])) for r in rows if (r["run"], r["quantity"]) == key])
        d = np.interp(theirs[:, 0], t, v) - theirs[:, 1]
        k = np.argmax(np.abs(d))
        print(
            f"{key[0]:15s} {key[1]:7s} start {v[0]:.4f} / {theirs[0, 1]:.4f}  rms {np.sqrt(np.mean(d**2)):.4f}  "
            f"largest {d[k]:+.4f} at t={theirs[k, 0]:.2f}  energy {np.ptp(E) / E[0]:.1e}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("run")
    r.add_argument("name", choices=QUENCHES)
    r.add_argument("--size", type=int, default=32768, help="configurations of a sample")
    r.add_argument("--points", type=int, default=241)
    r.add_argument("--span", type=int, default=20, help="most output times with one list")
    r.add_argument("--strict", type=float, default=1.0, help="divide the limits for the validity of a list by this")
    r.add_argument("--tolerance", type=float, default=1e-7)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path, default=HERE / "data")
    r.set_defaults(call=run)
    e = commands.add_parser("exact")
    e.add_argument("--out", type=Path, default=HERE / "data")
    e.set_defaults(call=exact)
    p = commands.add_parser("published")
    p.add_argument("source", type=Path)
    p.set_defaults(call=published)
    c = commands.add_parser("compare")
    c.add_argument("--data", type=Path, default=HERE / "data")
    c.set_defaults(call=compare)
    args = parser.parse_args()
    with jax.enable_x64():
        args.call(args)

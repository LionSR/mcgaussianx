r"""Phase diagram of SU(2) gauge theory with staggered fermions, arXiv:2607.26132.

`line` measures the fermions along lambda = 4/g^2, Fig. 3 and S3. `flux` treats lambda as an independent coupling and
minimizes from cos B_p = 1 and from cos B_p = -1, Fig. 2, S1 and S2. `static` is the limit g^2 = 0, where the links are
classical and the minimum over all of them needs no wavefunction. Signs and units are those of `su2_matter.py`.

    python phase_diagram.py line --g2 2.828427 --L 8
    python phase_diagram.py flux --g2 0.5 --lam -0.04 --L 4 --start -1
    python phase_diagram.py static --L 4 --lam -0.1 0 0.1
    python phase_diagram.py collect <directory>        # one table for every scan
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from gaussianx import experiment as ex
from su2_matter import problem, trace_fermions

import mcgaussianx as mc
from mcgaussianx.gauge import SU2, GaugeLattice, color_charge, link_moves, mesons, one_body, structure_factor

HERE = Path(__file__).parent


def observables(args, lattice, H):
    """The energy, the plaquettes and the correlations of the fermions, per site."""
    lengths = range(1, args.L // 2 + 1)

    def observe(state, links):
        G = one_body(state, links)
        density = jnp.einsum("sxaxa->x", G).real
        energy = H.local(state, links) / lattice.n_sites
        return {
            "energy": energy.real,
            "imaginary": energy.imag,
            "cos": jnp.mean(lattice.plaquette_traces(links)),
            "chiral": jnp.mean(lattice.signs * density),
            "color": jnp.mean(color_charge(G)),
            "structure": structure_factor(G, lattice.signs)[0],
            **{f"meson{r}": mesons(lattice, links, G, r)[0] for r in lengths},
        }

    return observe


def measure(args, state, sampler, chains, observe) -> dict:
    """Means and errors of all observables."""
    values = sampler.run(state, chains, args.draws, thin=args.thin, observe=observe, chunk=args.chunk)[1]
    values = {k: np.asarray(v) for k, v in values.items()}
    n = args.L**2
    row = {"variance": float((np.var(values["energy"]) + np.mean(values["imaginary"] ** 2)) * n**2)}
    for r in range(1, args.L // 2 + 1):
        G = values.pop(f"meson{r}")
        # The phase of every string is fixed by the staggered signs. The released plots take the modulus of every sample.
        values[f"meson{r}_samples"] = abs(G).mean((-2, -1))
        phase = G.mean((0, 1))
        phase = phase / abs(phase)
        values[f"meson{r}"] = (G * phase.conj()).real.mean((-2, -1))
    for name, v in values.items():
        e = mc.estimate(v.astype(float))
        row |= {name: e.mean, f"{name}_error": e.error, f"{name}_rhat": e.rhat}
    # The part of the structure factor from fluctuations of the links, which the paper leaves out.
    row["structure_links"] = float(n * np.var(values["chiral"]))
    return row


def save(args, name, row) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.json").write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps(row), flush=True)


def line(args) -> None:
    """The coupling line lambda = 4/g^2."""
    clock = time.perf_counter()
    args.lam = 4 / args.g2
    lattice, H, state = problem(args)
    state, sampler, chains, *_ = trace_fermions(args, lattice, H, state)
    row = {k: getattr(args, k) for k in ("L", "g2", "lam", "t", "mass", "maps", "steps", "chains", "seed")}
    row |= measure(args, state, sampler, chains, observables(args, lattice, H))
    row["seconds"] = round(time.perf_counter() - clock, 1)
    save(args, f"line_L{args.L}_g{args.g2:.4g}{'_maps' * args.maps}_s{args.seed}", row)


def flux(args) -> None:
    """One of the two branches at independent couplings."""
    clock = time.perf_counter()
    lattice, H, state = problem(args)
    state = state.matter.state(hopping=args.t, flux=args.start * args.width)
    local, center = link_moves(lattice)
    sampler = mc.Metropolis([mc.Block(local, repeat=4 * lattice.n_links), mc.Block(center)])
    key, history = jax.random.key(args.seed), []

    def start(sign, stage):
        """Chains with uniform flux; `sign` 0 stands for half of them in each sector."""
        x = jnp.tile(lattice.uniform(1 if sign >= 0 else -1), (args.chains, 1, 1))
        if sign == 0:
            x = x.at[::2].set(lattice.uniform(-1))
        return sampler.warmup(state, sampler.init(jax.random.fold_in(key, stage), state, x), args.warmup)

    chains = start(args.start, 0)
    for step, shift in ((0.05, 1e-2), (0.1, 1e-2), (0.1, 1e-3), (0.03, 1e-3)):
        rate = optax.sgd(min(step, 0.8 * float(H.longest_step)))
        state, chains, h = mc.minimize(
            state,
            (H,),
            sampler,
            chains,
            rate,
            steps=args.steps // 4,
            draws=1,
            thin=2,
            natural=True,
            shift=shift,
            chunk=args.chunk,
        )
        history.append(np.asarray(h.value)[-10:].mean() / lattice.n_sites)
        print("energy", history[-1], flush=True)
    row = {k: getattr(args, k) for k in ("L", "g2", "lam", "start", "t", "mass", "maps", "steps", "chains", "seed")}
    observe = observables(args, lattice, H)
    row |= measure(args, state, sampler, chains, observe)
    # Do chains that start in both sectors agree? If not, the state has two separate maxima.
    both = measure(args, state, sampler, start(0, 1), observe)
    row |= {f"{k}_both": both[k] for k in ("energy", "energy_rhat", "cos", "cos_error", "cos_rhat")}
    row |= {"history": history, "seconds": round(time.perf_counter() - clock, 1)}
    save(args, f"flux_L{args.L}_g{args.g2:g}_lam{args.lam:g}_{'up' if args.start > 0 else 'down'}_s{args.seed}", row)


def static(args) -> None:
    r"""Minimum of the fermion energy plus lambda (1 - cos B_p) over classical links, from uniform and random starts."""
    lattice = GaugeLattice((args.L, args.L), group=SU2(), staggered=True)
    n = lattice.n_sites
    mass = np.kron(np.diag(args.mass * lattice.signs), np.eye(2))

    def cos(links):
        return jnp.mean(lattice.plaquette_traces(links))

    def fermions(links):
        h = -args.t / 2 * lattice.hopping(links)
        return jnp.sum(jnp.linalg.eigvalsh(h + mass)[:n]) / n

    unit = lambda x: x / jnp.linalg.norm(x, axis=-1, keepdims=True)
    energy = lambda x, lam: fermions(unit(x)) + lam * (1 - cos(unit(x)))
    optimizer = optax.adam(optax.cosine_decay_schedule(0.05, args.steps))

    @jax.jit
    @jax.vmap
    def solve(x, lam):
        def step(carry, _):
            x, memory = carry
            update, memory = optimizer.update(jax.grad(energy)(x, lam), memory)
            return (unit(x + update), memory), None

        (x, _), _ = jax.lax.scan(step, (x, optimizer.init(x)), length=args.steps)
        return energy(x, lam), cos(x)

    # The lowest uniform backgrounds. Lines around the torus with the sign -1 are different static backgrounds with the same plaquettes.
    key = jax.random.key(args.seed)
    starts = []
    for flux in (1, -1):
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            x = np.array(lattice.uniform(flux)).reshape(2, args.L, args.L, 4)
            x[0, -1] *= a
            x[1, :, -1] *= b
            starts.append(x.reshape(-1, 4))
    up, down = np.array([fermions(x) for x in starts]).reshape(2, -1).min(1)
    noise = 0.05 * jax.random.normal(key, (len(starts), lattice.n_links, 4))
    starts = jnp.concatenate((unit(jnp.stack(starts) + noise), lattice.random(key, (args.random,))))
    for lam in args.lam:
        e, c = map(np.asarray, solve(starts, jnp.full(len(starts), lam)))
        best = np.argmin(e)
        row = {"L": args.L, "lam": lam, "energy": float(e[best]), "cos": float(c[best])}
        row |= {
            "energy_up": float(up),
            "energy_down": float(down + 2 * lam),
            "starts": len(starts),
            "steps": args.steps,
        }
        save(args, f"static_L{args.L}_lam{lam:g}", row)


def collect(args) -> None:
    """Write `phase_line.csv`, `phase_flux.csv` and `phase_static.csv`."""
    for scan in ("line", "flux", "static"):
        rows = [json.loads(p.read_text()) for p in args.data.glob(f"{scan}_*.json")]
        if not rows:
            continue
        rows.sort(key=lambda r: [r.get(k, 0) for k in ("L", "g2", "lam", "start", "seed")])
        names = list(dict.fromkeys(k for r in rows for k, v in r.items() if not isinstance(v, list)))
        table = [[f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "") for k in names] for r in rows]
        ex.write_rows(HERE / f"phase_{scan}.csv", table, names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for call in (line, flux, static):
        p = commands.add_parser(call.__name__, help=call.__doc__.splitlines()[0])
        p.set_defaults(call=call, dimension=2, pure=False, colors=2, baryons=0, fermion_electric=1.0)
        p.set_defaults(smaller=0, shift=0.0, degree=6, thin=5, map_layers=1, map_width=4)
        p.add_argument("--L", type=int, default=4)
        p.add_argument("--t", type=float, default=1.0)
        p.add_argument("--mass", type=float, default=0.5)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", type=Path, default=HERE / "phase_diagram")
        p.add_argument("--steps", type=int, default=800 if call is static else 200)
        if call is static:
            p.add_argument("--lam", type=float, nargs="+", required=True)
            p.add_argument("--random", type=int, default=8, help="number of random starts")
            continue
        p.add_argument("--g2", type=float, required=True)
        p.add_argument("--maps", action="store_true", help="add gauge-equivariant maps of the links")
        p.add_argument("--chains", type=int, default=512)
        p.add_argument("--warmup", type=int, default=200)
        p.add_argument("--draws", type=int, default=8)
        p.add_argument("--chunk", type=int, default=128)
        if call is flux:
            p.add_argument("--lam", type=float, required=True)
            p.add_argument("--start", type=int, choices=(1, -1), required=True)
            p.add_argument("--width", type=float, default=2.0, help="first coefficient of the plaquettes")
    p = commands.add_parser("collect", help=collect.__doc__.splitlines()[0])
    p.add_argument("data", type=Path)
    p.set_defaults(call=collect)
    args = parser.parse_args()
    with jax.enable_x64():
        args.call(args)

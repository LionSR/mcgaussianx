r"""SU(2) gauge theory with one species of staggered fermions, arXiv:2607.26131, on the line lambda = 4/g^2.

The Hamiltonian of the paper has the hopping amplitude t/2 and the magnetic energy lambda sum (1 - cos B_p). Its
staggered signs multiply to -1 around every plaquette. Here they are part of the links, which leaves a hopping
matrix without signs and turns cos B_p into -cos B_p. The printed values follow the convention of the paper.
Energies are per site.

    python su2_matter.py run --g2 2.828427 --L 8      # about two minutes on an A100
    python su2_matter.py collect data
"""

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import optax
from gaussianx import experiment as ex
from gaussianx.vqs.conditional import Amplitude

import mcgaussianx as mc
from mcgaussianx.gauge import SU2, GaugeLattice, GaugeMatter, KogutSusskind, Smearing

HERE = Path(__file__).parent


def constant(params, links):
    """Logarithm of a wavefunction of the links that is one everywhere."""
    return jnp.zeros(())


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class ScaledElectric(KogutSusskind):
    """A test, not a Hamiltonian: the electric energy from derivatives of the fermion state is multiplied by `weight`."""

    weight: jax.Array
    hermitian: ClassVar[bool] = False
    """This energy is no expectation value of an operator, so both sides must be differentiated."""

    def densities(self, state, theta):
        terms = super().densities(state, theta)
        # The electric energy is that of Psi_G plus that of the fermions. The cross term is imaginary, and only the
        # real part of the energy is used.
        fermions = super().densities(copy.replace(state, control=Amplitude((), constant)), theta)["electric"]
        return terms | {"electric": terms["electric"] - (1 - self.weight) * fermions}


def run(args) -> None:
    lattice, magnetic = GaugeLattice((args.L, args.L), group=SU2()), 4 / args.g2
    odd = tuple(int(x) for x in np.flatnonzero(lattice.signs < 0))
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (args.g2, -magnetic, args.t / 2, args.mass)), jnp.zeros(1))
    if args.fermion_electric != 1:
        fields = (lattice, H.g2, H.magnetic, H.t, H.mass, H.mu)
        H = ScaledElectric(*fields, jnp.asarray(args.fermion_electric))
    maps = {"backflow": Smearing(1, 4), "dressing": Smearing(1, 4)} if args.maps else {}
    state = GaugeMatter(lattice, (odd,), args.degree, **maps).state(
        hopping=args.t, flux=-0.8 * min(1.0, magnetic / args.g2)
    )
    sampler = mc.Metropolis([mc.Block(mc.sphere(0.5), repeat=4 * lattice.n_links), mc.Block(mc.reflect(lattice.cuts))])

    # Half of the chains start at cos B_p = 1, with the links in direction 2 equal to -1 on every other row, and
    # half at random. Every stage and the final sampling start again. Chains that only continue never visit most
    # configurations, and a state with maps can grow a second maximum of |Psi_G|^2 there, at high energy.
    key = jax.random.key(args.seed)
    ordered = np.zeros((lattice.n_links, 4))
    ordered[:, 0] = 1
    ordered[lattice.n_sites :, 0] = (-1.0) ** (np.arange(lattice.n_sites) // args.L)

    def start(state, stage, sweeps):
        a, b = jax.random.split(jax.random.fold_in(key, stage))
        x = lattice.random(a, (args.chains,)).at[::2].set(ordered)
        return sampler.warmup(state, sampler.init(b, state, x), sweeps)

    clock = time.perf_counter()
    history = []
    for stage, (step, shift) in enumerate(((0.05, 1e-2), (0.1, 1e-2), (0.1, 1e-2), (0.03, 1e-3))):
        chains = start(state, stage, args.warmup)
        optimizer = optax.sgd(min(step, 0.8 * float(H.longest_step)))
        state, chains, h = mc.minimize(
            state,
            (H,),
            sampler,
            chains,
            optimizer,
            steps=args.steps // 4,
            draws=1,
            thin=2,
            natural=True,
            shift=shift,
            chunk=args.chunk,
        )
        history.append(np.asarray(h.value))
    chains = start(state, len(history), 2 * args.warmup)

    def observe(state, links):
        terms = {k: jnp.sum(v) for k, v in H.densities(state, links).items() if k != "chemical"}
        total = sum(terms.values())
        slope = jax.grad(lambda s: state.control.log_psi(state.control.params, lattice.group.displace(links, s)))
        electric = args.g2 / 2 * jnp.sum(slope(jnp.zeros((lattice.n_links, 3))) ** 2)
        return {
            **{k: v.real / lattice.n_sites for k, v in terms.items()},
            "energy": total.real / lattice.n_sites + 2 * magnetic,
            "imaginary": total.imag / lattice.n_sites,
            "electric_of_links": electric / lattice.n_sites,
            "cos": -jnp.mean(lattice.plaquette_traces(links)),
        }

    chains, values = sampler.run(state, chains, args.draws, thin=5, observe=observe)
    values = {k: np.asarray(v, float) for k, v in values.items()}
    values["magnetic"] = values["magnetic"] + 2 * magnetic
    # The released data of the paper contain only this sum.
    values["fermions"] = values["hopping"] + values["onsite"]
    row = {
        "L": args.L,
        "g2": args.g2,
        "t": args.t,
        "mass": args.mass,
        "maps": args.maps,
        "fermion_electric": args.fermion_electric,
        "steps": 4 * (args.steps // 4),
        "chains": args.chains,
        "seed": args.seed,
    }
    for name, v in values.items():
        e = mc.estimate(v)
        row |= {name: e.mean, f"{name}_error": e.error, f"{name}_rhat": e.rhat}
    row["variance"] = float((np.var(values["energy"]) + np.mean(values["imaginary"] ** 2)) * lattice.n_sites**2)
    half = len(history[-1]) // 2
    row["drift_of_energy"] = float(history[-1][:half].mean() - history[-1][half:].mean()) / lattice.n_sites
    row["seconds"] = round(time.perf_counter() - clock, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    kind = "_maps" * args.maps + f"_w{args.fermion_electric:g}" * (args.fermion_electric != 1)
    name = f"L{args.L}_g{args.g2:.4g}_t{args.t:g}_m{args.mass:g}{kind}_s{args.seed}.json"
    (args.out / name).write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps(row), flush=True)


def collect(args) -> None:
    """Write `results.csv`, with the released value of the paper after every quantity that has one."""
    key = lambda r: (int(r["L"]), *(f"{float(r[k]):.4g}" for k in ("g2", "t", "mass")))
    published = {key(r): r for r in ex.read_rows(HERE / "published.csv")}
    compared = ("energy", "fermions", "electric_of_links", "magnetic", "cos")
    names = [
        "L",
        "g2",
        "t",
        "mass",
        "maps",
        "fermion_electric",
        "steps",
        "chains",
        "seed",
        "energy_rhat",
        "variance",
        "drift_of_energy",
        "electric",
    ]
    rows = [{"fermion_electric": 1.0} | json.loads(p.read_text()) for p in args.data.glob("*.json")]
    table = []
    for r in sorted(
        rows, key=lambda r: (r["L"], r["maps"], -r["fermion_electric"], -r["g2"], -r["t"], r["mass"], r["seed"])
    ):
        reference = published.get(key(r), {})
        values = [r[k] for k in names]
        for k in compared:
            values += [r[k], r[f"{k}_error"], reference.get(k, "")]
        table.append([f"{v:.6g}" if isinstance(v, float) else v for v in values])
    columns = [*names, *(f"{k}{end}" for k in compared for end in ("", "_error", "_published"))]
    ex.write_rows(args.data / "results.csv", table, columns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("run")
    r.add_argument("--g2", type=float, required=True)
    r.add_argument("--t", type=float, default=1.0)
    r.add_argument("--mass", type=float, default=0.5)
    r.add_argument("--L", type=int, default=4)
    r.add_argument("--degree", type=int, default=6, help="degree of the polynomial of the hopping matrix")
    r.add_argument("--maps", action="store_true", help="add gauge-equivariant maps of the links")
    r.add_argument(
        "--fermion-electric", type=float, default=1.0, help="test: factor on the electric energy of the fermion state"
    )
    r.add_argument("--chains", type=int, default=512)
    r.add_argument("--warmup", type=int, default=200)
    r.add_argument("--steps", type=int, default=200)
    r.add_argument("--draws", type=int, default=8)
    r.add_argument("--chunk", type=int, default=128)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path, default=HERE / "data")
    r.set_defaults(call=run)
    c = commands.add_parser("collect")
    c.add_argument("data", type=Path)
    c.set_defaults(call=collect)
    args = parser.parse_args()
    with jax.enable_x64():
        args.call(args)

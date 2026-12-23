"""Neural-network backflow for the periodic Hubbard model, arXiv:1807.10770, Tables II and III.

The reference determinant is an unrestricted Hartree-Fock state found by gaussianx. NetKet
samples and optimizes it, a spin-controlled rotation of it, or its neural backflow.

    python reproduce_1807_10770.py --grid test       # 2 x 3 sites, under a minute on a laptop
    python reproduce_1807_10770.py --grid table --shard 0 8
    python reproduce_1807_10770.py --grid table --output data/energies.csv
"""

from pathlib import Path
from time import perf_counter
from typing import Literal

import flax.linen as nn
import gaussianx as ng
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from gaussianx import experiment as ex

from mcgaussianx import models, netket

HERE = Path(__file__).parent


class Point(ex.Config):
    """One optimization, followed by an evaluation on fresh Markov chains."""

    shape: tuple[int, int] = (4, 4)
    down: int = 7
    up: int = 7
    U: float = 8.0
    ansatz: Literal["slater", "controlled", "backflow"] = "backflow"
    reference: Literal["hartree_fock", "free", "random"] = "hartree_fock"
    """Initial determinant: unrestricted Hartree-Fock, occupied hopping eigenstates, or random orbitals."""
    jastrow: bool = False
    """Multiply by the charge Jastrow factor that Table I includes in every wavefunction."""
    hidden: int = 256
    """Hidden neurons of each of the two networks."""
    steps: int = 2000
    samples: int = 2048
    chains: int = 512
    rate: float = 0.02
    diag_shift: float = 1e-3
    seed: int = 0
    validation: int = 2**18


class Options(ex.Config):
    grid: Literal["test", "pilot", "gap", "filling", "jastrow", "start", "table", "width", "size"] = "test"
    shard: tuple[int, int] = (0, 1)
    root: Path = ex.data_root("neural-backflow")
    output: Path | None = None
    """Write the finished points of the grid to this CSV file."""


class Orbitals(nn.Module):
    """One three-layer perceptron per spin, both reading all occupations as +1 or -1."""

    hidden: int
    sizes: tuple[int, int]

    @nn.compact
    def __call__(self, x):
        small = lambda key, shape, dtype: jax.random.uniform(key, shape, dtype, -0.005, 0.005)
        layer = lambda width: nn.Dense(width, param_dtype=jnp.float64, kernel_init=small, bias_init=small)
        s = 2.0 * x - 1.0
        return jnp.concatenate([layer(size)(nn.relu(layer(self.hidden)(s))) for size in self.sizes], -1)


def hartree_fock(p: Point, H):
    """Lowest of several unrestricted Hartree-Fock states from random starts."""
    n = p.shape[0] * p.shape[1]
    keys = jax.random.split(jax.random.key(1000 + p.seed), 2 * 16)

    def start(key, k):
        return jnp.linalg.qr(jax.random.normal(key, (n, k)))[0]

    x0 = ng.vqs.SpinSlater(
        jax.vmap(lambda k: start(k, p.down))(keys[:16]), jax.vmap(lambda k: start(k, p.up))(keys[16:])
    )
    return ng.minimizers.minimize_multistart(H, x0, max_steps=2000).checked()


def initial_determinant(p: Point, H):
    """The reference determinant of the ansatz; its orbitals are optimized with the network."""
    if p.reference == "hartree_fock":
        return hartree_fock(p, H).value
    n = p.shape[0] * p.shape[1]
    keys = jax.random.split(jax.random.key(2000 + p.seed), 2)
    noise = [jax.random.normal(key, (n, n)) for key in keys]
    if p.reference == "random":
        frames = [jnp.linalg.qr(a)[0] for a in noise]
    else:
        # The perturbation only selects orbitals in the partially filled shell.
        frames = [jnp.linalg.eigh(jnp.real(H.hopping) + 1e-6 * (a + a.T))[1] for a in noise]
    return ng.vqs.SpinSlater(frames[0][:, : p.down], frames[1][:, : p.up])


class ChargeJastrow:
    """The factor exp(-1/2 sum_ij v_ij n_i n_j) in front of another model, for total site occupations n."""

    def __init__(self, base):
        self.base = base

    def init(self, rngs, x, **options):
        n = jnp.shape(x)[-1] // 2
        return {"params": {"base": self.base.init(rngs, x, **options)["params"], "v": jnp.zeros((n, n))}}

    def apply(self, variables, x, *, mutable=False, **_):
        params = variables["params"]
        n = sum(jnp.split(jnp.asarray(x, params["v"].dtype), 2, axis=-1))
        out = self.base.apply({"params": params["base"]}, x) - 0.5 * jnp.einsum("...i,ij,...j->...", n, params["v"], n)
        return out if mutable is False else (out, {})


def model(p: Point, reference):
    if p.jastrow:
        return ChargeJastrow(model(ex.replace(p, jastrow=False), reference))
    if p.ansatz == "slater":
        return models.KetModel(reference)
    if p.ansatz == "controlled":
        zero = ng.transformations.SpinControlledRotation.zero(p.shape[0] * p.shape[1])
        return models.KetModel(ng.vqs.NonGaussian(reference, zero))
    return models.NeuralBackflow(reference, Orbitals(p.hidden, (reference.down.size, reference.up.size)))


def compute(p: Point, run: ex.Run):
    clock = perf_counter()
    H = ng.operator.Hubbard.square(p.shape, U=p.U)
    reference = initial_determinant(p, H)
    hilbert = netket.fermions(p.shape[0] * p.shape[1], p.down, p.up)
    h = netket.to_netket(H, hilbert)
    edges = [(int(i), int(j)) for i, j in np.argwhere(np.triu(np.asarray(H.hopping), 1))]
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=nk.graph.Graph(edges=edges), n_chains=p.chains, sweep_size=2 * (p.down + p.up)
    )
    state = nk.vqs.MCState(
        sampler, model(p, reference), n_samples=p.samples, n_discard_per_chain=8, seed=p.seed, sampler_seed=p.seed + 1
    )
    decay = lambda step: p.rate / (1 + step / (0.25 * p.steps))
    driver = nk.driver.VMC_SR(
        h, nk.optimizer.Sgd(decay), diag_shift=p.diag_shift, momentum=0.9, variational_state=state, mode="real"
    )
    log = nk.logging.RuntimeLog()
    setup, clock = perf_counter() - clock, perf_counter()
    try:
        driver.run(p.steps, out=log, show_progress=False, callback=netket.stop_outside_spectrum(H, p.down, p.up))
    except FloatingPointError as error:
        print(p, error)
        return {"failed_step": driver.step_count}
    training, clock = perf_counter() - clock, perf_counter()

    history = log.data["Energy"]
    # The validation chains start from new random configurations.
    fresh = netket.independent_state(
        state, n_samples=p.validation, n_discard_per_chain=200, chunk_size=8192, seed=p.seed + 101
    )
    metrics = {
        **netket.summary(fresh, h),
        "reference_energy": float(jnp.real(reference.expect(H))), "parameters": int(state.n_parameters),
        "setup_seconds": setup, "training_seconds": training, "validation_seconds": perf_counter() - clock,
        "device": jax.devices()[0].device_kind,
    }
    arrays = {"energy": np.real(np.asarray(history["Mean"])), "variance": np.asarray(history["Variance"])}
    run.save_state(state.parameters, "parameters.eqx")
    return metrics, arrays


COLUMNS = (
    "down", "up", "ansatz", "jastrow", "reference", "steps", "seed", "energy", "error", "variance", "rhat", "failed_step",
)


def grid(name: str) -> list[Point]:
    if name == "test":
        small = Point(shape=(2, 3), down=2, up=2, hidden=16, steps=100, samples=512, chains=64, validation=2**14)
        plain = [ex.replace(small, ansatz=a) for a in ("slater", "controlled", "backflow")]
        return plain + [ex.replace(small, ansatz=a, jastrow=True) for a in ("slater", "backflow")]
    if name == "pilot":
        return [Point(steps=100, validation=2**15)]
    if name == "gap":
        # Why does the error level off above the published one? One change at a time.
        base = Point(hidden=64)
        changes = [
            {}, {"steps": 8000}, {"rate": 0.005, "steps": 8000}, {"rate": 0.05}, {"samples": 8192, "chains": 2048},
            {"diag_shift": 1e-4}, {"reference": "free"}, {"reference": "random"},
        ]
        return [ex.replace(base, **c, seed=s) for c in changes for s in range(2)]
    fillings = [(6, 6), (7, 7), (8, 8)]
    if name == "filling":
        return [
            Point(down=d, up=u, ansatz=a, seed=s)
            for d, u in fillings for a in ("slater", "controlled", "backflow") for s in range(3)
        ]
    if name == "jastrow":
        return [
            Point(down=d, up=u, ansatz=a, jastrow=True, seed=s)
            for d, u in fillings for a in ("slater", "backflow") for s in range(3)
        ]
    if name == "start":
        short = [Point(reference="free", jastrow=True, seed=s) for s in range(4)]
        return short + [
            Point(down=d, up=u, ansatz=a, reference=r, jastrow=True, steps=8000, seed=s)
            for d, u in fillings for a in ("slater", "backflow") for r in ("hartree_fock", "free") for s in range(4)
        ]
    if name == "table":
        return list(dict.fromkeys(grid("filling") + grid("jastrow") + grid("start")))
    if name == "width":
        return [Point(hidden=w, seed=s) for w in (8, 16, 32, 64, 128, 256) for s in range(3)]
    return [Point(shape=(x, 4), down=7 * x // 4, up=7 * x // 4, hidden=16 * x, seed=s) for x in (8, 12, 16) for s in range(2)]


def main(options: Options) -> None:
    with jax.enable_x64():
        runs = ex.sweep(grid(options.grid), compute, shard=options.shard, root=options.root)
    rows = ex.records(runs)
    for row in rows:
        print({k: row[k] for k in row if k.split(".")[-1] in ("ansatz", "jastrow", "down", "hidden", "seed", "energy", "error", "variance", "reference_energy", "reference", "steps", "rate", "samples", "diag_shift", "rhat", "tau", "acceptance", "training_seconds", "validation_seconds")})
    if options.output is not None:
        ex.write_rows(options.output, [{k: row.get(k, "") for k in COLUMNS} for row in rows])


if __name__ == "__main__":
    ex.run_cli(Options, main)

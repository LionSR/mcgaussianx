r"""Three packages, one state: Renyi entropies from nothing but the kernel $\ln\rho(x,y)$.

gaussianx evaluates the density matrix of thermal fermions, `KernelModel` presents it to NetKet,
and netketx samples closed cycles of n replicas. The exact entropies follow from the levels.
Needs `mcgaussianx[netket]` and netketx (https://github.com/LionSR/FeedforwardTNS).

    python examples/renyi_with_netketx.py
"""

import jax
import jax.numpy as jnp
import netket as nk
import netketx as nkx
import numpy as np
from gaussianx.vqs.conditional import FermiGibbs
from netketx.sampler import renyi_samplers

from mcgaussianx.models import KernelModel

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
h = (h + h.conj().T) / 2
occupied = 1 / (1 + np.exp(np.linalg.eigvalsh(h)))
modes, graph, chains = nk.hilbert.SpinOrbitalFermions(4), nk.graph.Chain(4), 258
pairs, _ = renyi_samplers(modes, graph, n_chains=chains, sweep_size=16)
for n in (2, 3):
    cycles, diagonal = renyi_samplers(modes, graph, order=n, n_chains=chains, sweep_size=16)
    state = nkx.vqs.MCMixedState(
        pairs,
        KernelModel(FermiGibbs(jnp.asarray(h)), doubled=True),
        sampler_diag=diagonal,
        order=n,
        n_samples=chains * 128,
        n_samples_diag=chains * 128,
        n_discard_per_chain=20,
        seed=1,
        sampler_seed=2,
        **({} if n == 2 else {"sampler_cycle": cycles}),
    )
    entropy = state.entropy()[0]
    exact = np.sum(np.log(occupied**n + (1 - occupied) ** n)) / (1 - n)
    print(f"S_{n} = {entropy.mean.real:.4f} +- {entropy.error_of_mean:.4f}, exact {exact:.4f}")

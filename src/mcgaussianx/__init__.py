r"""Monte Carlo for fermions, bosons, spins, gauge fields and mixtures of them.

- `Metropolis`, `Block`, `Independent`: chains and direct samples of configurations with named fields.
- `flip`, `exchange`, `reflect`, `translate`, `shift`, `sphere`, `hamiltonian`, `independent`: moves of one field.
- `ClassicalField`, `LocalSweep`: fermions coupled to a classical field, traced exactly.
- `sample_both`, `hopping`: states and operators for fermions that are sampled together with the other fields.
- `minimize`, `natural_gradient`, `adaptive_natural_gradient`, `imaginary_time_step`: optimization of variational states.
- `estimate`, `jackknife`: means with errors that account for autocorrelation.
- `purity`: $\mathrm{tr}\,\rho^2$ of a density matrix from samples of its diagonal.
- `renyi_flow`, `log_ratio`: flow of a density matrix to its lowest Rényi-2 free energy, and free-energy differences.
- `mcgaussianx.unitary`: local operators under a unitary transformation, and their connected states.
- `mcgaussianx.gauge`: U(1) and SU(2) gauge theory with dynamical fermions in two or more dimensions.
- `mcgaussianx.models`: wavefunctions built on Gaussian states, among them neural ones.
- `mcgaussianx.netket`: samplers, operators and drivers for NetKet (optional).

States, operators and Wick's theorem come from `gaussianx`.
"""

from .density import purity
from .fields import ClassicalField
from .joint import hopping, sample_both
from .lowrank import LocalSweep
from .moves import Move, exchange, flip, hamiltonian, independent, reflect, shift, sphere, translate
from .optimize import adaptive_natural_gradient, imaginary_time_step, minimize, natural_gradient
from .renyi import log_ratio, renyi_flow
from .sampling import Block, Chains, Independent, Metropolis
from .statistics import Estimate, estimate, jackknife

__all__ = [
    "Block",
    "Chains",
    "ClassicalField",
    "Estimate",
    "Independent",
    "LocalSweep",
    "Metropolis",
    "Move",
    "adaptive_natural_gradient",
    "estimate",
    "exchange",
    "flip",
    "hamiltonian",
    "hopping",
    "imaginary_time_step",
    "independent",
    "jackknife",
    "log_ratio",
    "minimize",
    "natural_gradient",
    "purity",
    "reflect",
    "renyi_flow",
    "sample_both",
    "shift",
    "sphere",
    "translate",
]

"""Adapter to NetKet for lattice occupations and spins (`mcgaussianx[netket]`).

- `fermions`, `to_netket`: Hilbert spaces and Hamiltonians, down orbitals before up orbitals.
- `perfect_sampler`, `lattice_sampler`, `thermofield_sampler`: direct samples and Markov chains.
- `clipped_sr`, `adaptive_sr`, `stop_outside_spectrum`: stochastic reconfiguration that survives rare large local energies.
- `renew_chains`: new random starts for some of the chains during an optimization.
- `independent_state`, `summary`: energies on chains that the optimization never used.

The wavefunctions are those of `mcgaussianx.models`.
"""

from .measure import independent_state, summary
from .operators import fermions, to_netket
from .optimize import adaptive_sr, clipped_sr, renew_chains, stop_outside_spectrum
from .samplers import lattice_sampler, perfect_sampler, thermofield_sampler

__all__ = [
    "adaptive_sr",
    "clipped_sr",
    "fermions",
    "independent_state",
    "lattice_sampler",
    "perfect_sampler",
    "renew_chains",
    "stop_outside_spectrum",
    "summary",
    "thermofield_sampler",
    "to_netket",
]

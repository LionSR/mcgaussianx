"""Wavefunctions and density matrices with the methods `init` and `apply` of Flax and NetKet.

- `KetModel`: a Gaussian or non-Gaussian ket of `gaussianx`.
- `KernelModel`: a mixed or conditional state given by its kernel.
- `NeuralBackflow`: determinants whose orbitals depend on the configuration through any network.
- `NeuralThermofield`: purified thermal states with such orbitals.
- `NeuralGaussianPEPS`: Gaussian tensor networks whose tensors depend on the configuration.
  Its optimization is experimental: without a projection on a symmetry sector, runs from different seeds
  do not agree.
- `NeuralGaussianPEPO`: thermal density matrices of such networks, with the auxiliary modes summed exactly.
- `SymmetryProjected`: a fermionic model, projected on a one-dimensional representation of a symmetry group.
"""

from .backflow import NeuralBackflow
from .base import Model
from .kets import KernelModel, KetModel
from .peps import NeuralGaussianPEPO, NeuralGaussianPEPS
from .symmetry import SymmetryProjected
from .thermofield import NeuralThermofield

__all__ = [
    "KernelModel",
    "KetModel",
    "Model",
    "NeuralBackflow",
    "NeuralGaussianPEPO",
    "NeuralGaussianPEPS",
    "NeuralThermofield",
    "SymmetryProjected",
]

r"""U(1), SU(2) and SU(3) lattice gauge theory with dynamical fermions, in the basis of the links.

A state is $|\Psi\rangle=\int d\theta\,\Psi_G(\theta)\,|\theta\rangle\otimes|\Psi_F(\theta)\rangle$ with a function of closed loops
$\Psi_G$ and Slater determinants $\Psi_F(\theta)$. The links $\theta$ are sampled without truncation and the
fermions are traced exactly. No sign problem arises at any filling, since the weight is $|\Psi_G|^2$.

The occupied orbitals are the columns of $g(h(\theta))D$. Here $h_{xy}(\theta)=U_{xy}$ is the covariant
hopping matrix, with $U_{xy}=e^{i\theta_{xy}}$ for U(1), $D$ selects the sites that are occupied at strong coupling, and $g$ is a variational
polynomial. A gauge transformation rotates the rows and columns of $h^nD$ site by site, so the
state obeys Gauss's law for every $g$. At half filling $g=1$ is the ground state at strong coupling, and
a step function $g$ fills the negative levels of $-h(\theta)$. This is close to the ansatz of Bender, Emonts
and Cirac (arXiv:2304.05916, Eq. 16), which has an independent angle for every pair of levels
$\pm\lambda_i(\theta)$. Here the angle is a function of $\lambda_i(\theta)$, and $h(\theta)$ is not diagonalized.

The parts are independent of each other: `groups` holds the algebra of one link, `lattice` the geometry,
`maps` gauge-equivariant functions of the links, `matter` the wavefunctions, `backflow` orbitals that also depend
on the occupations, `periodic` Gaussian states without fermions for ground states and quenches, `electric`
derivatives along the links, `moves` updates of the links, `hamiltonian` the energy and `observables` correlations
of the fermions.
"""

from .backflow import GaugeBackflow
from .electric import laplacian
from .groups import SU2, SU3, U1
from .hamiltonian import KogutSusskind
from .lattice import GaugeLattice
from .maps import Identity, LinkMap, Smearing
from .matter import GaugeMatter, covariant_orbitals
from .moves import link_moves, rotate, twist
from .observables import color_charge, mesons, one_body, spin_correlations, structure_factor
from .peps import GaussianPEPS, GaussianPEPSSweep
from .periodic import Heights, PeriodicGaussian, PlaquetteModes, Windings, log_wilson_loop, split_field

__all__ = [
    "SU2",
    "SU3",
    "U1",
    "GaugeBackflow",
    "GaugeLattice",
    "GaugeMatter",
    "GaussianPEPS",
    "GaussianPEPSSweep",
    "Heights",
    "Identity",
    "KogutSusskind",
    "LinkMap",
    "PeriodicGaussian",
    "PlaquetteModes",
    "Smearing",
    "Windings",
    "color_charge",
    "covariant_orbitals",
    "laplacian",
    "link_moves",
    "log_wilson_loop",
    "mesons",
    "one_body",
    "rotate",
    "spin_correlations",
    "split_field",
    "structure_factor",
    "twist",
]

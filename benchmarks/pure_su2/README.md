# SU(2) gauge theory without fermions in two and three dimensions

Reproduction of Spriggs, Greplova, Carrasquilla and Nys, [arXiv:2509.12323v1](https://arxiv.org/abs/2509.12323v1), with another ansatz. It follows the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/) of gaussianx. The scope and the rules of the comparison were written on 2027-01-01, before the runs at the couplings that were still missing. Seven couplings on 4×4×4 were computed before that.

Eq. (1) of the paper, divided by $g^2/a_s$, with $\lambda=4/g^4$:

$$
\frac{a_s}{g^2}H=\frac12\sum_{\ell,a}E^a_\ell E^a_\ell+\lambda\sum_p\left(1-\frac12\mathrm{Tr}\thinspace P_p\right)
$$

All energies below are per plaquette in these units, as in the released data.

## Scope

| Target | What the authors calculate | Here |
|---|---|---|
| Fig. 2, left | energy of the network relative to that of a two-body Jastrow state, 12×12, 16 values of $\lambda$ from 0.1 to 30 | energies at all 16 values |
| Fig. 2, middle | Creutz ratio $\chi$, 12×12, the same values | all 16 values |
| Fig. 2, right | average plaquette, 4×4×4, 15 values from 0.1 to 15 | all 15 values |
| Fig. 7 | relative energy, 4×4×4, the same values | energies at all 15 values |
| Fig. 4, Table I | ten forms of their network on 4×4 | excluded: a comparison of their architectures |
| Fig. 5, Fig. 6 | energy during their training and rescaled variance of their states | excluded: properties of their optimization |

Figs. 1 and 3 have no data. The expansions of Chin et al. in Fig. 2 (right) are shown there for comparison and are not repeated.

## Reference values

[`published.csv`](published.csv) has the numbers of the [release](https://doi.org/10.5281/zenodo.17120431), version 1.0.0 (CC BY 4.0), as they are. The paper has no table of energies.

- **Errors of the energies.** The script `postprocess_observables.py` of the release divides the standard deviation of the samples by their number $N$ and not by $\sqrt N$. We multiply the released errors by $\sqrt N$, which is 256. The samples are treated as independent. The paper leaves these errors out of its figures.
- **Errors of the loops** are the interquartile range of the averages of the sites. They measure the spread of one site and not the error of the lattice average. We divide them by $1.35\sqrt{N_x}$ for $N_x$ sites, as for independent sites with a normal distribution.
- The errors do not contain incomplete optimization. The authors write in Appendix D that the network has possibly not converged at intermediate $\lambda$ on 4×4×4.

## Rules of the comparison

1. Settings of the paper: the lattices, the values of $\lambda$, and 65536 samples for energies and plaquettes and 524288 for the Creutz ratio. The ansatz and its optimization are ours.
2. Both energies are upper bounds up to their statistical errors. We give the signed difference, ours minus that of the network. It counts as agreement below two combined standard errors.
3. $\chi$ is compared where the average of the 2×2 loop in both calculations is at least five times its error. Elsewhere it is not determined.
4. Every coupling has two seeds. A run is valid if R-hat is below 1.01 for the energy and the plaquette. Runs that fail stay in the data. They are repeated with the regularization 0.2 instead of 0.05.
5. A state is converged if the two seeds agree within three combined standard errors.

`--shift 0.05`, 400 steps and 1024 chains were chosen on 4×4×4 at the first seven couplings, after runs with 0.01 failed. At $\lambda=2$ a shift of 0.05 failed as well and 0.2 is used. These settings are kept for all other couplings and for 12×12.

## Results

The runs are not finished.

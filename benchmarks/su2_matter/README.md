# SU(2) and SU(3) gauge theory with staggered fermions

Variational Monte Carlo for SU(2) links and one species of staggered fermions with two colors, after [arXiv:2607.26131](https://arxiv.org/abs/2607.26131), on the line $\lambda=4/g^2$ with $t=1$, $m=0.5$.

$$
H=\frac{g^2}{2}\sum_\ell E_\ell^2+\lambda\sum_p(1-\cos B_p)+\frac t2\,(\text{hopping with staggered signs})+m\sum_x(-1)^x n_x
$$

## Comparison with the released data

The single terms agree at weak and intermediate coupling on 8×8. The total energies and the strong-coupling results do not.

Values on the 8×8 torus, energies per site, this package / [released data](https://doi.org/10.5281/zenodo.21649862) of Fig. 9. Statistical errors of this package are at most 0.0025.

| $g^2$ | $\langle\cos B_p\rangle$ | magnetic energy | electric energy of $\Psi_G$ | mass and hopping |
|---|---|---|---|---|
| 0.365 | 0.863 / 0.859 | 1.503 / 1.530 | 1.255 / 1.158 | −1.084 / −1.061 |
| 0.632 | 0.764 / 0.764 | 1.492 / 1.494 | 1.088 / 1.035 | −1.078 / −1.060 |
| 1.155 | 0.568 / 0.564 | 1.498 / 1.484 | 0.737 / 0.728 | −1.064 / −1.054 |
| 2.828 | 0.166 / 0.158 | 1.179 / 1.195 | 0.119 / 0.104 | −1.010 / −1.038 |
| 6.325 | 0.035 / 0.040 | 0.610 / 0.611 | 0.011 / 0.011 | −0.915 / −1.026 |
| 20 | 0.003 / −0.002 | 0.199 / 0.199 | 0.000 / 0.002 | −0.713 / −0.961 |

- On 8×8 and for $g^2\le2.8$ the fermion terms agree within 3% and $\langle\cos B_p\rangle$ within 0.01. The electric energy of $\Psi_G$ is 1% to 14% higher here.
- For $g^2\ge6.3$ the released fermion energies on 8×8 are 12% and 35% lower than ours. At $g^2=20$ ours is −0.713 for all three sizes and agrees with perturbation theory below.
- On 4×4 the differences are larger. At $g^2=1.155$ we find 0.570 / 0.525 for $\langle\cos B_p\rangle$, 0.731 / 0.586 for the electric energy of $\Psi_G$ and 1.489 / 1.647 for the magnetic energy.
- The released row for 4×4 and $g^2=20$ carries the labels $t=0.1$ and $m=1$, but its values do not fit these parameters. We do not use it. We did not compute the released points at $g^2=0.1$.

### Total energy

The column `E_total_n` of Fig. 9 is the sum of the four terms above and leaves out the electric energy from derivatives of the fermion state. The full energy is released with Fig. 6. The table has ours without maps / the mean of the last five cycles there, per site and with the constant $\lambda$:

| $g^2$ | 4×4 | 6×6 | 8×8 |
|---|---|---|---|
| 0.365 | 1.680 / 1.691 | 1.696 / 1.649 | 1.697 / 1.638 |
| 0.632 | 1.537 / 1.540 | 1.541 / 1.498 | 1.541 / 1.481 |
| 1.155 | 1.233 / 1.269 | 1.234 / 1.196 | 1.235 / 1.178 |
| 2.828 | 0.414 / 0.387 | 0.415 / 0.322 | 0.415 / 0.304 |

**The energies at $g^2=2.8$ disagree, and we do not know why.** On 4×4 the released energy is 0.387. Our state with maps has 0.4125, and its local energy has a standard deviation of only 0.004 per site, so a ground state at 0.387 is very unlikely for the Hamiltonian above. The released energies per site also fall with the size of the lattice, by 0.08 from 4×4 to 8×8, while ours change by less than 0.001. At weaker coupling the released energies on 8×8 are 3% to 5% below ours. There a better ansatz could explain it, because our maps lower the energy on 4×4 by a similar amount.

## Strong coupling

Energies per site for $g^2=20$ on 4×4, without the constant $\lambda$:

| $t$ | $m$ | this package | second order in $t$ | Table I, algorithm | Table I, perturbation theory |
|---|---|---|---|---|---|
| 0.5 | 1.0 | −1.0265 | −1.0263 | −1.0626(53) | −1.0668 |
| 0.2 | 1.0 | −1.0045 | −1.0042 | −1.0104(9) | −1.0107 |
| 0.1 | 1.0 | −1.0014 | −1.0011 | −1.0026(2) | −1.0027 |
| 0.5 | 0.5 | −0.5296 | −0.5294 | −0.5756(95) | −0.5669 |

The column "second order" is $-m-t^2/(3g^2/8+2m)$ from the Hamiltonian above. We checked the shift of one link by a separate exact diagonalization, which is not part of this folder. It is half of the published formula when $m\ll g^2$: the state $U_{ab}|0\rangle$ has norm $1/\sqrt2$, and Appendix C of the paper treats it as normalized.

The energies of the algorithm in Table I are 5 to 7 standard errors below ours. They agree within 1.2 standard errors with $-m-t^2/(3g^2/32+2m)$, in which the electric energy of a link is four times smaller. This may be a hint to the origin of both disagreements. The next section tests such a factor against the released data of Figs. 6 and 9. The points of Table I were not computed again with it.

Spriggs et al. ([arXiv:2612.19469](https://arxiv.org/abs/2612.19469)) study the same Hamiltonian with an independent code and also find an error in the published formula. Their energies on 4×4 in Table 2, −1.02651(123), −1.00525(154), −1.00141(232) and −0.52878(120) in the order of the rows above, agree with ours within one standard error. This supports our values and not those of Table I.

## Test: a quarter of the electric energy of the fermions

The electric energy has a part from the derivatives of $\Psi_G$ and one from the derivatives of the fermion state. With `--fermion-electric 0.25` the second part is multiplied by 1/4 and all parameters are optimized again. This energy does not belong to the Hamiltonian above. Values on 8×8, energies per site with the constant $\lambda$:

| $g^2$ | energy, ours | energy, with 1/4 | energy, released | mass and hopping, ours | with 1/4 | released |
|---|---|---|---|---|---|---|
| 0.365 | 1.697 | 1.681 | 1.638 | −1.084 | −1.085 | −1.061 |
| 0.632 | 1.541 | 1.513 | 1.481 | −1.078 | −1.080 | −1.060 |
| 1.155 | 1.235 | 1.178 | 1.178 | −1.064 | −1.070 | −1.054 |
| 2.828 | 0.415 | 0.298 | 0.304 | −1.010 | −1.049 | −1.038 |
| 6.325 | −0.143 | −0.316 | not released | −0.915 | −1.030 | −1.026 |
| 20 | −0.416 | −0.578 | not released | −0.713 | −0.946 | −0.961 |

- On 8×8 the factor removes most of the difference of the total energies at 1.155 and 2.828, which then agree within 0.001 and 0.006, and of the fermion terms at 6.3 and 20, within 0.4% and 2%. Not every term improves: at 1.155 the fermion terms move from 1.0% to 1.5% below the released value.
- At 0.365 and 0.632 the released energies stay 2% to 3% lower. The sum of the magnetic energy and the electric energy of $\Psi_G$ is lower there by 0.07 and 0.05. A better $\Psi_G$ could explain this, but we did not test it.
- On 4×4 the factor does not help. The released energies there, 1.269 at 1.155 and 0.387 at 2.828, lie above ours with 1/4, 1.180 and 0.298. We did not run 6×6 with the factor.
- The energies with the factor at 6.3 and 20 are not converged. Their local energy has a large variance, and 4×4 and 8×8 differ by 0.005 and 0.03 per site, against less than 0.0001 without the factor.

The electric energy of the fermions in the released data is the total energy of Fig. 6 minus the other terms of Fig. 9. Divided by ours without the factor, it is

| $g^2$ | 4×4 | 6×6 | 8×8 |
|---|---|---|---|
| 0.365 | 1.02 | 0.46 | 0.44 |
| 0.632 | 1.11 | 0.35 | 0.30 |
| 1.155 | 0.56 | 0.36 | 0.32 |
| 2.828 | 0.49 | 0.41 | 0.34 |

Our values change by less than 3% between the lattices at 2.828. **So the released data contain less electric energy of the fermions on the larger lattices, but no constant factor describes them, and we do not know the cause.** The formulas in the paper contain no such factor, its perturbation theory uses the usual electric energy of a link, and the released files hold data and plotting scripts but no code of the simulation.

## Equivariant maps

With `--maps`, the fermions and $\Psi_G$ see links from a gauge-equivariant network. This goes beyond the paper. Energies per site on 4×4, with the constant $\lambda$:

| $g^2$ | without maps | with maps | variance without | variance with |
|---|---|---|---|---|
| 0.632 | 1.5370(18) | 1.4745(7) | 3.4 | 0.54 |
| 1.155 | 1.2331(12) | 1.2012(4) | 1.6 | 0.2 |
| 2.828 | 0.41439(22) | 0.41248(6) | 0.048 | 0.0036 |
| 6.325 | −0.14304(3) | −0.14313(2) | 0.001 | 0.00052 |
| 20 | −0.41560(1) | −0.41560(1) | 6.3e-06 | 6.7e-06 |

At $g^2=0.632$ three seeds agree within their errors. At $g^2=0.365$ there is no valid result with maps. In all three seeds some chains that start at random configurations stay in a region of high energy where $|\Psi_G|^2$ of the network is as large as in the normal region. Their rows in `data/results.csv` have R-hat above 9. Chains that only continue from the optimization do not show this.

## Exact energies on 2×2

`exact.py` diagonalizes the Hamiltonian on the 2×2 torus with four fermions in a basis of gauge-invariant states. A site has one basis state for every way to couple its four links and its fermions to a singlet. The largest spin $j$ of a link, or the sum of $2j$ over the eight links, is limited. The lowest eigenvalue comes from the Lanczos solver of SciPy. Every limit gives an upper bound of the energy, so the values fall toward the exact one.

| $g^2$ | limit | gauge-invariant states | energy per site | $\langle\cos B_p\rangle$ | weight at the limit |
|---|---|---|---|---|---|
| 1.155 | $\sum 2j\le14$ | 848,042 | 1.0137 | 0.565 | 2.3e-2 |
| 1.155 | $\sum 2j\le16$ | 2,318,076 | 0.9796 | 0.592 | 1.0e-2 |
| 2 | $\sum 2j\le14$ | 848,042 | 0.64947 | 0.3489 | 6e-4 |
| 2 | $\sum 2j\le16$ | 2,318,076 | 0.64911 | 0.3500 | 8e-5 |
| 2.828 | $j\le1$ | 95,252 | 0.36147 | 0.1824 | 2.4e-2 |
| 2.828 | $j\le3/2$ | 1,866,348 | 0.36055 | 0.1849 | 2.9e-4 |
| 6.325 | $j\le3/2$ | 1,866,348 | −0.16448 | 0.0357 | 2e-7 |
| 20 | $j\le3/2$ | 1,866,348 | −0.42098 | 0.0034 | 5e-12 |

The energies for $g^2\ge2$ are converged to about 0.0001. **At $g^2=1.155$ the energy still falls by 0.034 in the last step, so there is no exact reference at this or weaker coupling.** `exact.csv` has all values.

## Backflow

With `--backflow`, the orbitals also depend on the number of fermions on every site. Then the fermions are no longer Gaussian at fixed links, and links and fermions are sampled together. Gauss's law stays exact. This goes beyond the paper too. Energies per site on 2×2, with the constant $\lambda$:

| $g^2$ | neither | maps | backflow | maps and backflow | exact |
|---|---|---|---|---|---|
| 1.155 | 1.0730(40) | 1.0117(32) | 0.9602(3), 0.9612(4), 0.9612(3) | 0.95616(7), 0.95616(6) | below 0.9796 |
| 2 | | | | 0.64946(8), 0.64926(13) | 0.64911 |
| 2.828 | 0.3891(18) | 0.3848(19) | 0.3627(2), 0.3624(2), 0.3625(2) | 0.36137(11), 0.36130(11) | 0.36055 |
| 6.325 | −0.1494(12) | −0.1510(14) | −0.1640(1), −0.1637(1), −0.1639(2) | −0.16389(9), −0.16367(13) | −0.16448 |

- Where the exact energy is known, maps and backflow together are 0.0001 to 0.0009 per site above it. At $g^2=2.828$ this is 3% of the error of the state without networks.
- No energy lies below an exact one that is converged.
- At $g^2=6.325$ the maps add nothing to the backflow.

There is no exact value on 4×4:

| $g^2$ | neither | maps | backflow | maps and backflow |
|---|---|---|---|---|
| 1.155 | 1.2331(12) | 1.2012(4) | 1.2135(3), 1.2138(3), 1.2131(3) | 1.19690(7), 1.19690(7), 1.19688(7) |
| 2.828 | 0.41439(22) | 0.41248(6) | 0.41180(9), 0.41186(9), 0.41182(9) | 0.41026(6), 0.41027(5), 0.41029(5) |
| 6.325 | −0.14304(3) | −0.14313(2) | −0.14650(6), −0.14651(6), −0.14652(5) | |

- Several values in one cell are different random seeds. At $g^2=1.155$, three times as many steps with the backflow alone give 1.2124(3).
- The released energy at $g^2=2.828$, 0.387, is still 0.023 below the best state. The disagreement above remains.

## SU(3)

With `--colors 3` the links are SU(3) matrices and every site holds up to three fermions. The center of SU(3) has no element −1, so the staggered signs stay in the hopping. `--baryons` adds baryons to half filling, each with one fermion of every color.

The determinant of one staggered species in given links in imaginary time is never negative for SU(2), at any real chemical potential: the hopping matrix commutes with $\sigma_2K$, whose square is −1. For SU(3) it is complex, also at half filling with $m\neq0$. Here the fermions are part of a wavefunction, and its weight is positive for every group and filling.

Exact energies per site on 2×2 with the constant $\lambda$, where the largest sum of $p+q$ over the links is 6 at half filling and 8 with one baryon:

| $g^2$ | half filling | one baryon added |
|---|---|---|
| 2 | 0.6702 | 1.2816 |
| 4 | −0.13139 | 0.42141 |
| 8 | −0.48067 | 0.00713 |

At $g^2=4$ and 8 a change of the limits moves them by at most 0.00001. At $g^2=2$ the value with one baryon still falls by 0.0012 when the limit rises from 6 to 8, and half filling with the limit 6 has 1.4% of its weight there. `exact_su3.csv` has all values. Variational results are not included yet.

## Commands

```sh
python su2_matter.py run --g2 2.828427 --L 8       # about 140 s on one A100
python su2_matter.py run --g2 2.828427 --L 4 --maps
python su2_matter.py run --g2 2.828427 --L 8 --fermion-electric 0.25    # the test, no Hamiltonian
python su2_matter.py run --g2 2.828427 --L 4 --maps --backflow    # about 17 minutes
python su2_matter.py collect data
python exact.py --largest 2 --g2 2.828427          # j <= 1, seconds on a CPU
python exact.py --colors 3 --largest 2 --flux 6 --g2 4 --fermions 9    # SU(3) with one baryon added
python exact.py --largest 5 --flux 16 --g2 2       # 40 minutes and 123 GB with an earlier version that stored the whole matrix
```

Every stage of the optimization and the final sampling start new chains, half of them at random configurations. One random seed per point, except where noted.

`published.csv` contains numbers from the released data (CC BY 4.0).

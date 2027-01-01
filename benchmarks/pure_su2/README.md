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
| Fig. 2, left | energy of the network relative to that of a two-body Jastrow state, 12×12, 16 values of $\lambda$ from 0.1 to 30 | all 16 values |
| Fig. 2, middle | Creutz ratio $\chi$, 12×12, the same values | partial: the 13 values from 0.4 on. The paper also draws $\lambda=0.3$, which rule 3 excludes |
| Fig. 2, right | average plaquette, 4×4×4, 15 values from 0.1 to 15 | all 15 values |
| Fig. 7 | relative energy, 4×4×4, the same values | all 15 values, but the released energies are not those of a state, see below |
| Fig. 4, Table I | ten forms of their network on 4×4 | excluded: a comparison of their architectures |
| Fig. 5, Fig. 6 | energy during their training and rescaled variance of their states | excluded: properties of their optimization |

The reproduction is **partial**: $\chi$ is not determined at the smallest $\lambda$, and the released energies of Fig. 7 are not those of a state. Figs. 1 and 3 have no data. The expansions of Chin et al. in Fig. 2 (right) are shown there for comparison and are not repeated.

## Reference values

**The released energies on 4×4×4 use one of the three planes.** `get_all_node_ids_for_plaquettes` in `VMC/src/lattice.py` returns one plaquette per site, in the plane of the first two axes. `postprocess_observables.py` adds $\lambda(1-\langle W\rangle)$ of these plaquettes to the electric energy of all links, divided by the number of all plaquettes. This has three consequences in three dimensions. Two dimensions have one plane and are not affected.

- The released energy is an estimate of the energy per plaquette only if the three planes are equivalent in the state, and it is **not an upper bound**. This holds for the network and for the Jastrow state, and hence for both energies in Fig. 7.
- Its error is large, because the fluctuations of the electric and the magnetic energy no longer cancel. At strong coupling $\lambda\sqrt{(1/64-1/192)/4}/256$ gives $2.0\times10^{-5}$ at $\lambda=0.1$, which is the released error after the correction by $\sqrt N$ below.
- The released plaquette is that of one plane, and ours is the average over the three.

**The planes differ in the released samples.** `planes.py` evaluates all three in the 1024 samples that are released for each of four couplings. $W_{01}$ agrees with the released plaquette. The correction $\lambda(W_{01}-\bar W)$ has to be added to the released energy, and its error is that of the samples:

| $\lambda$ | $W_{01}$, $W_{02}$, $W_{12}$ | correction | ours minus released energy | after the correction |
|---|---|---|---|---|
| 0.6 | 0.1989, 0.1952, 0.1971 | +0.0011(9) | +0.0013(1) | +0.0002(9) |
| 0.8 | 0.2488, 0.2544, 0.2542 | −0.0029(12) | −0.0029(1) | +0.0001(12) |
| 1 | 0.3198, 0.3243, 0.3258 | −0.0035(14) | −0.0045(2) | −0.0010(14) |
| 15 | 0.8448, 0.8432, 0.8450 | +0.0065(58) | −0.050(6) | −0.057(8) |

From 0.6 to 1 the single plane explains the difference of the energies within the errors. At 15 it does not.

The released energy minus $\lambda(1-\langle W\rangle)$ is their electric energy of all links. We compare this as well, since it has the same definition on both sides.


[`published.csv`](published.csv) has the numbers of the [release](https://doi.org/10.5281/zenodo.17120431), version 1.0.0 (CC BY 4.0), as they are. The paper has no table of energies.

- **Errors of the energies.** The script `postprocess_observables.py` of the release divides the standard deviation of the samples by their number $N$ and not by $\sqrt N$. We multiply the released errors by $\sqrt N$, which is 256. The samples are treated as independent. The paper leaves these errors out of its figures.
- **Errors of the loops** are the interquartile range of the averages of the sites. They measure the spread of one site and not the error of the lattice average. We divide them by $1.35\sqrt{N_x}$ for $N_x$ sites, as for independent sites with a normal distribution.
- **The Creutz ratio** in the release is the average over the sites of the logarithm in Eq. (11), or, where a site has no real logarithm ($\lambda=0.1$ and 0.3 to 0.5), the logarithm with the averaged loops. Ours is the logarithm with the averaged loops. We form it in the same way from the released loops, which changes their value by 3.4% at $\lambda=0.6$, by 1.3% at 0.7, and by at most 0.02% from 2 on. The released error, a bootstrap over the sites, is kept.
- The error of the electric energy combines those of the energy and the plaquette as if they were independent.
- The errors do not contain incomplete optimization. The authors write in Appendix D that the network has possibly not converged at intermediate $\lambda$ on 4×4×4.

## Rules of the comparison

1. Settings of the paper: the lattices, the values of $\lambda$, and 65536 samples for energies and plaquettes and 524288 for the Creutz ratio. On 12×12 we use 524288 for all quantities. The ansatz and its optimization are ours.
2. On 12×12 both energies are upper bounds up to their statistical errors, and on 4×4×4 only ours. We give the signed difference, ours minus that of the network. It counts as agreement below two combined standard errors.
3. $\chi$ is compared where the average of the 2×2 loop in both calculations is at least five times its error. Elsewhere it is not determined.
4. Every coupling has two seeds. A run is valid if R-hat is below 1.01 for the energy and the plaquette. Runs that fail stay in the data. They are repeated with the regularization 0.2 instead of 0.05.
5. A state is converged if the two seeds agree within three combined standard errors. The error of their average is the larger of the statistical one and that from their difference.

**Changed after the audit**, when the results were known: the comparison of the electric energies, the formula for $\chi$, the last sentence of rule 5, the planes of the released samples, and the remark on upper bounds in rule 2. Before, rule 5 was tested for the energy only.

`--shift 0.05`, 400 steps and 1024 chains were chosen on 4×4×4 at the first seven couplings, after runs with 0.01 failed at $\lambda=2$ and 4. At $\lambda=2$ a shift of 0.05 failed as well and 0.2 is used. These settings are kept for all other couplings and for 12×12.

## Results

![Figs. 2 and 7 of the paper with our values](figure.webp)

On 12×12 our energies agree with those of the network within 0.1%, although the ansatz is another one. On 4×4×4 the released energies allow no statement about which state is lower. [`comparison.csv`](comparison.csv) has every value with its error and the signed difference, ours minus the network, in percent and in combined standard errors.

| Quantity | Largest difference | Within two errors | Result |
|---|---|---|---|
| Fig. 2, left: energy, 12×12 | −0.10% at $\lambda=2$ | 6 of 16 | compared |
| Fig. 2, middle: $\chi$, 12×12 | +6.7% at $\lambda=30$ | 6 of 13 | compared; not determined below $\lambda=0.4$ |
| Fig. 2, right: plaquette, 4×4×4 | +4.9% at $\lambda=0.8$ | 4 of 15 | compared; one plane against three |
| Fig. 7: energy, 4×4×4 | −1.15% at $\lambda=15$ | 2 of 15 | partial; the released value is not the energy of a state |
| not in the paper: electric energy, 4×4×4 | +7.1% at $\lambda=0.8$ | 8 of 15 | compared |
| not in the paper: plaquette, 12×12 | −1.16% at $\lambda=0.7$ | 5 of 16 | compared |

No panel counts as matched, since the ansatz and its optimization differ.

### 12×12

- **Energy.** For $\lambda\le6$ ours is lower than that of the network or equal to it within two errors. The differences are at most 0.004% up to $\lambda=1$, −0.10% at 2 and −0.07% at 6. For $\lambda\ge10$ it is higher, by 0.023%, 0.031% and 0.042% at 10, 15 and 30. Their network is the better state there.
- **Plaquette.** The largest difference, −1.16% at $\lambda=0.7$, is 17 errors. As a consistency check of our runs, the derivative of our energies gives $1-dE/d\lambda=0.2208$, next to 0.2211 from our samples. The release has 0.2237.
- **Creutz ratio.** From $\lambda=2$ on it differs by 1.3% to 6.7%, with both signs and by more than six errors. It is the logarithm of a ratio of four loops that nearly cancel, so small differences of the states can be enhanced. We have no third calculation that could decide which value is better.

### 4×4×4

- **Energy.** At $\lambda=0.1$, 0.2, 0.3, 0.4 and 0.6 the released energies are lower than ours by 2.5, 10, 2.5, 2.5 and 12 errors. At $\lambda=0.2$ the released one, 0.19295(4), is also below second-order perturbation theory, $\lambda-\lambda^2/6=0.19333$. At 0.7 to 6 they are higher by 0.06% to 0.5%. The single plane explains the differences at 0.6, 0.8 and 1, see above. We therefore draw no conclusion from the others either.
- **At $\lambda=15$** ours is lower by 1.15%, and the released error is ten times that at 10. The single plane does not explain this.
- **Plaquette and electric energy** differ most at $\lambda=0.8$, by 4.9% and 7.1%. The electric energy has the same definition on both sides, so the states differ there. As a consistency check of our runs, the derivative of our energies gives a plaquette of 0.2633, next to 0.2631 from our samples. The release has 0.2509 in one plane, and the average over three planes in its samples is 0.2525(5).

## What the maps contribute

The same calculation on 4×4×4 with simpler states, two seeds each, energies per plaquette. One to three layers of stout smearing with constants have 12 numbers per layer:

| $\lambda$ | Jastrow | one layer | two layers | three layers | small network | share of the gain from one layer |
|---|---|---|---|---|---|---|
| 1 | 0.84133 | 0.83522 | 0.83496 | 0.83488 | 0.83511 | 98.2% |
| 2 | 1.41309 | 1.36724 | 1.36431 | 1.36317 | 1.36549 | 96.3% |
| 4 | 2.15103 | 2.07481 | 2.07190 | 2.07062 | 2.07365 | 98.5% |
| 6 | 2.69834 | 2.61481 |  |  | 2.61402 | 99.1% |
| 10 | 3.56652 | 3.46967 | 3.46652 | 3.46488 | 3.46928 | 99.6% |
| 15 | 4.43402 | 4.32139 | 4.31751 | 4.31599 | 4.32082 | 99.5% |

- The Jastrow state couples all pairs of plaquettes. The constants smear the links inside it (`--map-width 0`, `--map-layers`), and the small network is that of the comparison above, one layer with four channels.
- **Almost all of the gain comes from the smearing, and not from the network. Two and three layers of constants are better than one layer with a network** at all five couplings where they were run, by 0.02% to 0.17%. Below $\lambda=0.5$ the three states agree within 0.05%.
- Two layers with eight channels failed at $\lambda=2$ and 10 for both seeds: some chains stay at high energy, with R-hat between 2 and 47. `ladder.csv` has all runs, with `valid` false for these.

## Convergence and failed runs

- All runs of the comparison have R-hat below 1.003 for the energy and the plaquette.
- **The energies are converged, the loops at weak coupling are not.** The energies of the two seeds differ by at most 1.8 combined errors. Their plaquettes differ by 9.4, 7.8 and 3.3 errors on 12×12 at $\lambda=4$, 6 and 10 and by 3.9 on 4×4×4 at 1, their $\chi$ by 3.7 on 12×12 at 4, and single larger loops by up to 13. Two states with the same energy can differ in the loops. The errors in `comparison.csv` contain this spread, but two seeds determine it only roughly.
- **First trials.** With `--shift 0.01` the chains were stuck at $\lambda=2$ and 4 with the small network, but not at 6, and with 0.05 at $\lambda=2$. The last one has R-hat 1.14 and the energy 1.3645, which is lower than the 1.3655 of the valid runs. They are in `data/trials`. The shift 0.2 at $\lambda=2$ was chosen after this.
- The samples of the last run are drawn from new chains, half of them started at random.

## Cost

One A100 per run, in double precision. Times contain compilation, 400 steps of optimization with 1024 samples, and the final samples.

| Runs | Number | Time of one | Total |
|---|---|---|---|
| 12×12, 524288 samples | 32 | 73 min | 39 GPU hours |
| 4×4×4, 65536 samples | 30 | 30 min | 15 GPU hours |
| simpler and larger states | 84 | 7 to 59 min | 31 GPU hours |
| first trials | 7 | 7 to 30 min | 2 GPU hours |

The authors take 14000 steps in two dimensions and 19000 in three, also with 1024 samples. They do not state a time in hours, so we do not compare the cost.

## Audit

Two independent agents checked this record before the merge and wrote neither the code nor the text. The first found the single plane, the disagreement of the seeds in the loops, and the other definition of $\chi$. The second recomputed all tables of the corrected version with its own script, found the same numbers up to one rounding, and showed from the released samples that the single plane explains the energies from $\lambda=0.6$ to 1. The text above contains the corrections of both. The values for two and three layers of constants were added after the second audit.

## Commands

```sh
cd ../su2_matter
python su2_matter.py run --dimension 2 --L 12 --pure --maps --chains 1024 --draws 512 --steps 400 --chunk 64 --shift 0.05 --g2 1 --seed 0 --out ../pure_su2/data
python su2_matter.py run --dimension 3 --L 4 --pure --maps --chains 1024 --draws 64 --steps 400 --chunk 64 --shift 0.05 --g2 1 --seed 0 --out ../pure_su2/data
python su2_matter.py run --dimension 3 --L 4 --pure --maps --map-width 0 --chains 1024 --draws 64 --steps 400 --chunk 64 --shift 0.05 --g2 1 --seed 0 --out ../pure_su2/data/ladder
cd ../pure_su2; python compare.py
python planes.py FOLDER    # the samples of the release
```

`--g2` is $2/\sqrt\lambda$, and the program adds the magnetic term $4/g^2$ per plaquette. Its energies per site are divided by $g^2$ and the number of plaquettes per site.

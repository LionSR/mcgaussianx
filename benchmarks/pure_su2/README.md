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

![Figs. 2 and 7 of the paper with our values](figure.webp)

**All four panels are covered at every coupling that the authors released.** On 12×12 our energies agree with those of the network within 0.1%, although the ansatz is another one. `comparison.csv` has every value with its error, the signed difference and R-hat. Differences are ours minus the network. They are given in percent and in combined standard errors.

| Panel | Largest difference | Within two errors | Result |
|---|---|---|---|
| Fig. 2, left: energy, 12×12 | −0.10% at $\lambda=2$ | 6 of 16 | compared |
| Fig. 2, middle: $\chi$, 12×12 | +6.7% at $\lambda=30$ | 7 of 13 | compared; not determined below $\lambda=0.4$ |
| Fig. 2, right: plaquette, 4×4×4 | +4.9% at $\lambda=0.8$ | 4 of 15 | compared |
| Fig. 7: energy, 4×4×4 | −1.15% at $\lambda=15$ | 2 of 15 | compared |

No panel counts as matched, since the ansatz and its optimization differ. All differences above two errors remain in the table, including those far too small to change the figure.

### Energies on 12×12

- For $\lambda\le6$ our energy is lower than that of the network or equal to it within the errors. The differences are at most 0.004% up to $\lambda=1$, −0.10% at 2 and −0.07% at 6.
- For $\lambda\ge10$ it is higher, by 0.023%, 0.031% and 0.042% at 10, 15 and 30. Their network is the better state there.

### Energies on 4×4×4

- **Strong coupling.** Second-order perturbation theory gives $\lambda-\lambda^2/6$ per plaquette: 0.098333, 0.193333 and 0.285000 at $\lambda=0.1$, 0.2 and 0.3. Ours are 0.098334, 0.193342 and 0.285043. The released energies lie below all three, by 2.5, 10 and 1.7 of their errors. The next order of the theory is not included here, but it is small at $\lambda=0.2$, where our variance is also small. A variational energy cannot be below the ground state, so the errors computed from the released files are too small there. We do not know why.
- **Crossover.** At $\lambda=0.7$ to 4 our energies are 0.1% to 0.5% lower. The authors write that the network has possibly not converged at some couplings in three dimensions.
- **Weak coupling.** We agree at 10 within 0.02%. At 15 ours is 1.15% lower, and the released samples have an error ten times that at 10.

### Plaquettes and Creutz ratios

- The plaquettes of 4×4×4 differ most at $\lambda=0.8$ and 1, by 4.9% and 3.0%, where our energies are lower as well. Elsewhere the difference is at most 2%.
- $\chi$ agrees up to $\lambda=1$. From $\lambda=2$ on it differs by 1.3% to 6.7%, with both signs, much more than the errors. It is the logarithm of a ratio of four loops that nearly cancel, so small errors of the states are enhanced. Our two seeds differ by up to 0.6% at $\lambda=4$. We have no third calculation that could decide which value is better.

## What the maps contribute

The same calculation on 4×4×4 with simpler states, two seeds each, energies per plaquette:

| $\lambda$ | Jastrow | with 12 constants | with a small network | share of the gain from the constants |
|---|---|---|---|---|
| 1 | 0.84133 | 0.83522 | 0.83511 | 98% |
| 2 | 1.41309 | 1.36724 | 1.36549 | 96% |
| 4 | 2.15103 | 2.07481 | 2.07365 | 98% |
| 6 | 2.69834 | 2.61481 | 2.61402 | 99% |
| 10 | 3.56652 | 3.46967 | 3.46928 | 99.6% |
| 15 | 4.43402 | 4.32139 | 4.32082 | 99.5% |

- The Jastrow state couples all pairs of plaquettes. The constants are one layer of stout smearing of the links inside it (`--map-width 0`), and the small network is that of the comparison above, one layer with four channels.
- **Almost all of the gain comes from the smearing, and not from the network.** Below $\lambda=0.5$ the three states agree within 0.05%.
- Two layers with eight channels failed at $\lambda=2$ and 10 for both seeds: some chains stay at high energy, with R-hat between 2 and 47. `ladder.csv` has all runs, with `valid` false for these.

## Convergence and failed runs

- All runs of the comparison have R-hat below 1.003, and the two seeds differ by at most 1.8 combined errors. This does not exclude a common error of the ansatz.
- **First trials.** With `--shift 0.01` the chains were stuck at $\lambda=2$ and 4 with the small network, and with 0.05 at $\lambda=2$. They are in `data/trials`. The shift 0.2 at $\lambda=2$ was chosen after this.
- The samples of the last run are drawn from new chains, half of them started at random.

## Cost

One A100 per run, in double precision. Times contain compilation, 400 steps of optimization with 1024 samples, and the final samples.

| Runs | Number | Time of one | Total |
|---|---|---|---|
| 12×12, 524288 samples | 32 | 73 min | 39 GPU hours |
| 4×4×4, 65536 samples | 30 | 30 min | 15 GPU hours |
| simpler and larger states | 64 | 7 to 58 min | 18 GPU hours |

The authors take 14000 steps in two dimensions and 19000 in three, also with 1024 samples. They do not state a time in hours, so we do not compare the cost.

## Commands

```sh
cd ../su2_matter
python su2_matter.py run --dimension 2 --L 12 --pure --maps --chains 1024 --draws 512 --steps 400 --chunk 64 --shift 0.05 --g2 1 --seed 0 --out ../pure_su2/data
python su2_matter.py run --dimension 3 --L 4 --pure --maps --chains 1024 --draws 64 --steps 400 --chunk 64 --shift 0.05 --g2 1 --seed 0 --out ../pure_su2/data
python su2_matter.py run --dimension 3 --L 4 --pure --maps --map-width 0 --chains 1024 --draws 64 --steps 400 --chunk 64 --shift 0.05 --g2 1 --seed 0 --out ../pure_su2/data/ladder
cd ../pure_su2; python compare.py
```

`--g2` is $2/\sqrt\lambda$, and the program adds the magnetic term $4/g^2$ per plaquette. Its energies per site are divided by $g^2$ and the number of plaquettes per site.

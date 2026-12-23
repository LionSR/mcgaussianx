# Thermal Hubbard model from a purified neural state (`arXiv:2512.04663`)

Fig. 1(C) of J. Nys and J. Carrasquilla, *Fermionic neural Gibbs states*, [arXiv:2512.04663v1](https://arxiv.org/abs/2512.04663v1): total energy of the 4×4 Hubbard model with 7 electrons of each spin, cooled from β = 0.2 to 4.

![Energies against inverse temperature, and their distance from the Lanczos reference](cooling.webp)

The mean of six seeds follows our finite-temperature Lanczos energies at high temperature and lies above them at low temperature. At β = 4 the difference is 0.042, 0.113 and 0.200 for U = 1, 2 and 4, which is 0.2%, 0.6% and 1.3% of the energy. At β ≤ 0.5 it is at most 0.09, about twice its error or less.

| U = 4, β = 4 | Channels | Samples | Step | Seeds | Energy above Lanczos |
|---|---|---|---|---|---|
| main run | 16 | 16384 | 0.01 | 6 | 0.200 |
| | 8 | 16384 | 0.01 | 2 | 0.219 |
| | 32 | 16384 | 0.01 | 2 | 0.181 |
| | 16 | 8192 | 0.01 | 2 | 0.203 |
| | 16 | 16384 | 0.005 | 2 | 0.203 |

## Differences from the paper

- The reference is our own Lanczos calculation. The paper prints no energies, and its curves are not digitized, so nothing is compared with them directly.
- The network is smaller (13856 parameters) and has no Jastrow factor. The runs do not tell which of the two causes the remaining bias.
- Each step solves the projected equation of motion with samples of |ψ|^1.5; the paper fits each step by fidelity.
- The start at β = 0.2 is inferred from the figure.
- The sampling power, the predictor of each step and the network were chosen on this same problem, so these runs are not an independent test of the method.
- At β ≤ 0.5 the seeds scatter by 0.06 to 0.17, more than the sampling error of one run. The quoted errors are therefore standard errors over seeds.

## Files

```sh
python reproduce_2512_04663.py --grid test --output data/four_sites.csv      # exact reference
python reproduce_2512_04663.py --grid square --output data/cooling.csv       # 18 runs
python reproduce_2512_04663.py --grid convergence --output data/convergence.csv
python reference.py --grid square --output data/reference.csv
python figures.py                                                            # deviations.csv and the figure
```

`--shard i n` splits a grid between jobs. One main run takes 14 minutes on a V100 GPU. The reference uses 128 random vectors per coupling, each about 10 minutes on one core.

| File | Content |
|---|---|
| `data/cooling.csv` | main curves, six seeds per coupling; `error` is the sampling error of one run |
| `data/convergence.csv` | U = 4 with other channels, samples and step |
| `data/reference.csv` | finite-temperature Lanczos energies with jackknife errors, the number of vectors and the lowest level |
| `data/four_sites.csv` | a small run with energies from exact diagonalization |
| `data/deviations.csv` | means over seeds with standard errors, minus the reference |

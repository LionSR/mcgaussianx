# Thermal Hubbard model from a purified neural state (`arXiv:2512.04663`)

Fig. 1(C) of J. Nys and J. Carrasquilla, *Fermionic neural Gibbs states*, [arXiv:2512.04663v1](https://arxiv.org/abs/2512.04663v1): total energy of the 4×4 Hubbard model with 7 electrons of each spin, cooled from β = 0.2 to 4.

![Energies against inverse temperature, and their distance from the Lanczos energies](cooling.webp)

Left: the panel of the paper with our energies, which are means of six seeds. The lines are the energies of the finite-temperature Lanczos method, and the dashed lines the ground states. Right: distance from the Lanczos energies, for our means (lines, with the standard error over the seeds) and for the published values (dots, read from the figure in the TeX source).

Mean distance from the Lanczos energies, for the published values at all multiples of 0.01 in β and for ours at the multiples of 0.05 ([`agreement.csv`](data/agreement.csv)):

| β | U = 1, paper | U = 1, ours | U = 2, paper | U = 2, ours | U = 4, paper | U = 4, ours |
|---|---:|---:|---:|---:|---:|---:|
| 0.2 to 0.5 | 0.013 | 0.052 | −0.039 | 0.067 | −0.019 | 0.078 |
| 0.5 to 1 | −0.011 | 0.029 | 0.005 | 0.046 | 0.039 | 0.073 |
| 1 to 2 | 0.021 | 0.021 | 0.038 | 0.038 | 0.089 | 0.082 |
| 2 to 3 | 0.026 | 0.022 | 0.075 | 0.064 | 0.157 | 0.145 |
| 3 to 4 | 0.043 | 0.035 | 0.118 | 0.096 | 0.215 | 0.188 |

Both calculations lie above the exact energies at low temperature, and more so for strong coupling. At β = 4 our distance is 0.2%, 0.6% and 1.3% of the energy for U = 1, 2 and 4. The published values have statistical errors of about 0.2 at β = 0.2 and of 0.01 to 0.03 at β = 4, which make their means in the table uncertain by 0.03 in the first row, 0.015 in the second and at most 0.006 in the others.

The settings change our distance for U = 4 at β = 4 by at most 0.02 ([`deviations.csv`](data/deviations.csv)):

| | Channels | Samples | Step | Seeds | Distance |
|---|---|---|---|---|---|
| main run | 16 | 16384 | 0.01 | 6 | 0.203 |
| | 8 | 16384 | 0.01 | 2 | 0.222 |
| | 32 | 16384 | 0.01 | 2 | 0.184 |
| | 16 | 8192 | 0.01 | 2 | 0.206 |
| | 16 | 16384 | 0.005 | 2 | 0.206 |

## Differences from the paper

- The network is smaller (13856 parameters) and has no Jastrow factor.
- Each step solves the projected equation of motion with samples of |ψ|^1.5; the paper fits each step by fidelity.
- The start at β = 0.2 is inferred from the figure.
- The sampling power, the predictor of each step and the network were chosen on this same problem, so these runs are not an independent test of the method.
- At β ≤ 0.5 the seeds scatter by 0.06 to 0.17, more than the sampling error of one run. The errors are therefore standard errors over seeds.

## Reference

The Lanczos energies are those of the shared library of reference results (`gaussianx.ed.ftlm`). It holds the lowest states of every symmetry sector exactly and an average over ten random vectors for the others. The standard errors are at most 0.014. The published reference, thermal pure quantum states, agrees with them within 0.010. Without the library the script computes them, which takes hours for each coupling.

## Files

```sh
python reproduce_2512_04663.py --figures four_sites     # four sites, about a minute
python reproduce_2512_04663.py --shard 0 6              # one sixth of the runs on 4 x 4 sites
python reproduce_2512_04663.py --stage collect          # write the tables and draw
python digitize_2512_04663.py <source>                  # read the published values
```

One main run takes 14 minutes on a V100 GPU.

| File | Content |
|---|---|
| `data/cooling.csv` | main curves, six seeds per coupling; `error` is the sampling error of one run |
| `data/convergence.csv` | U = 4 with other channels, samples and step |
| `data/four_sites.csv` | a small run with energies from exact diagonalization |
| `data/reference.csv` | Lanczos energies with their standard errors; `beta` = inf stands for the ground state |
| `data/published.csv` | energies of the paper, its reference and its ground states |
| `data/deviations.csv` | means over seeds with standard errors, and their distance `above` the reference |
| `data/agreement.csv` | the first table above |

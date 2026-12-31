# Neural backflow for the Hubbard ground state (`arXiv:1807.10770`)

Table II and Figs. 9 to 11 of D. Luo and B. K. Clark, *Backflow transformations via neural networks for quantum many-body wave functions*, Phys. Rev. Lett. **122**, 226401 (2019), [arXiv:1807.10770v2](https://arxiv.org/abs/1807.10770v2): ground state of the periodic 4×4 Hubbard model at U/t = 8 with 6, 7 and 8 electrons of each spin (fillings 0.75, 0.875 and 1). The wavefunction is a determinant times a charge Jastrow factor. A neural network adds a correction to the orbitals that depends on all occupations.

![Error of the energy against the number of hidden neurons and against the variance](fig9_11.webp)

Stars are the values of the paper. Circles are means over four seeds, and their bars go from the lowest to the highest seed ([`fig9_11.csv`](data/fig9_11.csv)).

- At the fillings 0.75 and 0.875 the errors with 32 or more hidden neurons agree within 0.08 percentage points. With 16 we find 0.97% instead of 0.74%, and 2.21% instead of 2.17%. With 8, one of the four seeds stops at 1.70% and 4.73%, and the other three end between 1.20% and 1.23% (paper 1.17%) and between 2.89% and 3.04% (paper 2.95%).
- At half filling our errors are larger by 0.08 to 0.49 percentage points. The published variance rises from 0.44 to 0.61 between 64 and 256 hidden neurons, although the error decreases. Our variance decreases with the error, down to 0.25.

Relative error of the energy in percent, against exact diagonalization ([`table2.csv`](data/table2.csv)):

| Filling | Exact energy | Slater–Jastrow, paper | Slater–Jastrow, ours | Backflow, paper | Backflow, ours |
|---|---:|---:|---:|---:|---:|
| 0.75 | −14.9253 | 3.6 | 3.93 | 0.631 | 0.572 |
| 0.875 | −11.8688 | 5.4 | 5.25 | 1.156 | 1.506 |
| 1 | −8.4689 | 5.9 | 6.77 | 2.714 | 3.015 |

Our backflow values are means of four seeds with 256 hidden neurons and 8000 steps from the orbitals of free electrons; the seeds differ by at most 0.04 percentage points. The Slater–Jastrow values are means of three seeds with 2000 steps from unrestricted Hartree–Fock orbitals.

## Differences and open questions

- **Backflow at filling 0.875.** Table II prints 1.156%, but Fig. 10 shows 1.562% for the same state, and the energy per site of −0.730 in Table III corresponds to 1.59%. Our 1.506% agrees with the last two. The 1.4% in the text belongs to another wavefunction, with pairing.
- **Backflow at filling 0.75.** The published 0.631% is the energy with 128 hidden neurons, the widest network in Fig. 9. With 128 we find 0.596%, and the 0.572% in the table belongs to 256.
- **Slater–Jastrow.** The optimization has several end points. At filling 0.75 the three runs with 2000 steps end between 3.90% and 3.96%, and the best run with 8000 steps at 3.47%, on both sides of the published 3.6%. Runs with 8000 steps are unstable: of 24, seven stopped because the energy was not finite or stayed outside of the spectrum, and four ended more than 60% above the ground state ([`energies.csv`](data/energies.csv)). The table therefore uses the runs with 2000 steps, all of which finished.
- **Optimizer.** The paper moves every parameter against the sign of its derivative by a random length, or uses RMSprop, which it names for the fillings 0.75 and 1. We use stochastic reconfiguration with 2048 samples from 512 chains, the learning rate 0.02 / (1 + step / (0.25 steps)), the diagonal shift 0.001 and the momentum 0.9.
- **Start.** The paper starts from the orbitals of an optimized restricted Slater–Jastrow wavefunction, and we start from free electrons or from unrestricted Hartree–Fock orbitals. With 6, 7 or 8 electrons of each spin, free electrons fill a part of a shell of six degenerate orbitals. A small random perturbation of the hopping, different for every seed, selects the occupied ones.
- **Not calculated:** larger lattices, the Kagome lattice and the wavefunctions with pairing.

`energies.csv` also holds runs without the Jastrow factor, and runs with the spin-controlled rotation of this library in place of the network. After 2000 steps the errors at the three fillings are 23.5%, 20.3% and 29.0% for the determinant, 5.3%, 8.2% and 15.3% (between 9.0% and 27.2%) with the rotation, and 0.69%, 1.72% and 3.22% with the network.

## Files

```sh
python reproduce_1807_10770.py --figures six_sites     # five small states, under a minute
python reproduce_1807_10770.py --shard 0 8             # one eighth of the optimizations
python reproduce_1807_10770.py --stage collect         # write the tables and draw
python digitize_1807_10770.py <source>                 # read Figs. 9 to 11 from the TeX source of the paper
```

An optimization with 8000 steps and 8 to 128 hidden neurons takes 12 to 23 minutes on a V100 GPU.

| File | Content |
|---|---|
| `data/energies.csv` | 97 runs with 256 hidden neurons: energy on fresh Markov chains, its error and variance, or the step at which the run stopped |
| `data/narrower.csv` | 60 runs with 8 to 128 hidden neurons |
| `data/six_sites.csv` | five small states on 2×3 sites with the exact energy |
| `data/exact.csv` | energies from exact diagonalization, taken from the shared library of reference results |
| `data/table2.csv`, `data/fig9_11.csv` | the comparisons above |
| `data/published_tables.csv`, `data/published_figures.csv` | values of the paper |

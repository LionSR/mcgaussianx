# Neural backflow for the Hubbard ground state

D. Luo and B. K. Clark, Phys. Rev. Lett. **122**, 226401 (2019), [arXiv:1807.10770v2](https://arxiv.org/abs/1807.10770v2), Table II: periodic 4×4 Hubbard model at U/t = 8. A network adds a correction to the orbitals of a determinant that depends on all occupations.

Error of the energy in percent, against exact diagonalization:

| Filling | Exact energy | Slater–Jastrow, paper | Slater–Jastrow, ours | Backflow, paper | Backflow, ours |
|---|---|---|---|---|---|
| 0.75 | −14.9253 | 3.6 | 3.93 | 0.631 | 0.572 |
| 0.875 | −11.8688 | 5.4 | 5.25 | 1.156 | 1.506 |
| 1 | −8.4689 | 5.9 | 6.77 | 2.714 | 3.015 |

Our backflow values are means of four seeds with 8000 steps from free-electron orbitals; the seeds differ by at most 0.02 points. The Slater–Jastrow values are means of three seeds with 2000 steps from unrestricted Hartree–Fock orbitals.

## What does not agree, and what is open

- **Filling 0.875.** Table II prints 1.156%. The energy per site of −0.730 in Table III corresponds to about 1.5%, and the figure of the paper for this state reads 1.57%. Our 1.506% agrees with these two and not with Table II. The 1.4% quoted in the text belongs to a different state, a pairing state.
- **Slater–Jastrow at filling 0.75.** An independent rerun of one seed gave −14.4040(35), or 3.49%, where the saved value is −14.3349(39), or 3.96%. The end point of this optimization is not reproducible, so our 3.93% carries an uncertainty of about half a point.
- **Long Slater–Jastrow runs** are unstable. Of 24 runs with 8000 steps, seven stopped because the energy was not finite or stayed outside the spectral bounds, and others ended far above the ground state. The table uses the runs with 2000 steps, all of which finished.
- **Optimizer.** The paper uses RMSprop for the systems of Table II. We use stochastic reconfiguration with 2048 samples on 512 chains, learning rate 0.02 / (1 + step / (0.25 steps)), diagonal shift 0.001 and momentum 0.9.
- **Network.** We use 256 hidden neurons at every filling; the paper uses 128 at filling 0.75.
- The free-electron reference has open shells, so its orbitals are one choice among degenerate ones.
- Larger lattices, the Kagome lattice and the pairing states of the paper are not calculated.

The Jastrow factor is in the script for this comparison only; it is not part of the library.

## Files

`published.csv` holds the values of the paper, `data/energies.csv` one row per run, `data/exact.csv` the Lanczos energies.

```sh
python reproduce_1807_10770.py --grid test       # 2 x 3 sites, under a minute
python reproduce_1807_10770.py --grid table --shard 0 8
python exact.py
```

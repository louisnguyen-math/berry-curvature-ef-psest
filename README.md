# Berry curvature in exact factorization and phase-space electronic structure theory

Code and data for the paper of the same title by Louis Nguyen.

The paper compares the Berry curvature of exact factorization with the curvature carried by the electronic operator $\hat\Gamma$ of phase-space electronic structure theory. The two differ by a missing curvature with two parts, the electronic lag and the curl of $\hat\Gamma$:

$$B_{ij} = \partial_i a_j-\partial_j a_i + 2\hbar\,\mathrm{Im}\langle D_i^\perp\phi|D_j^\perp\phi\rangle + i\hbar\langle\hat F_{ij}\rangle .$$

## Contents

| Folder | What it holds |
|---|---|
| `code/` | the calculations |
| `results/` | the output behind each table and figure, as text |
| `data/` | normal modes, curvature tensors and paths, as NumPy files |
| `figures/` | scripts and TikZ sources for the figures |

## Install

Tested with Python 3.13.

```
pip install -r requirements.txt
```

Run every command from the top folder of the repository.

## Tables

| Paper | Command | Output |
|---|---|---|
| Table II | `python code/missing_response.py H2O d:aug-cc-pvtz`<br>`python code/missing_response.py NH3 d:cc-pvtz`<br>`python code/missing_response.py H2CO d:cc-pvdz` | `table2_missing_response.txt` |
| Table III | `python code/shin_metiu.py 10`<br>`python code/shin_metiu.py 200` | `table3_shin_metiu.txt` |
| Table IV, NH3 | `python code/vibrational_g.py NH3 d:cc-pvtz 0.2 0 low 15N` | `g_NH3_larger_basis.txt` |
| Table IV, CH4 | `python code/vibrational_g.py CH4 d:cc-pvtz 0.1,0.2,0.3 0 low` | `g_CH4_larger_basis.txt` |
| Table IV, PF3 | `python code/vibrational_g.py PF3 d:cc-pvtz 0.2 0 low` | `g_PF3_larger_basis.txt` |
| Table IV, ranges for NH3 and PF3 | the same with `d:cc-pvdz 0.1,0.2,0.3` | `g_*_smaller_basis.txt` |
| Methane line average | `python code/methane_lines.py` | `methane_lines.txt` |
| Table V, PBE0 | add `xc=pbe0` and use `none` for the widths | `g_PBE0.txt` |
| Tables V and VI, London orbitals | `python code/london_g.py PF3 aug-cc-pvtz HF low T` | `london_*.txt` |
| Rotational factor of PF3 | `python code/london_rotational_g.py aug-cc-pvtz,HF` | `london_PF3_rotational.txt` |
| Table VI, functionals and mode shape | `python code/pf3_tests.py` | `pf3_tests.txt` |
| Table VI, anharmonic motion | `python code/pf3_anharmonic_average.py PF3 cc-pvdz 5` | `pf3_anharmonic_average.txt` |

In the output, `da` is the part carried by $\hat\Gamma$, `g PS` is that part plus the bare nuclei, and `g exact` is the total. Widths are in units of the van der Waals radius. A basis written `d:cc-pvdz` is cc-pVDZ, uncontracted, with functions added that represent nuclear derivatives.

In Table IV the curl is the total minus the other terms. The output lists the curl calculated directly from its definition, so it differs from the table by the closure error, which is printed beside it. Some files contain a second vibration of the molecule that the paper does not discuss.

## Figures

| Paper | Data | Output |
|---|---|---|
| Fig. 2, molecules | `code/mode_shapes.py` | `Fig5_Three_Molecules` |
| Fig. 3, topological charge | `code/topological_charge.py` | `Fig2_Topological_Charge` |
| Fig. 4, conical intersection | `code/stretched_cone.py` | `Fig3_Stretched_Cone` |
| Fig. 5, missing force | `code/nuclear_paths.py` | `Fig4_Missing_Force` |

`bash run_figures.sh` draws all figures from the stored data. Figure 1 is a TikZ drawing only.

## Checks

- `code/gamma_formula_check.py` writes $\hat\Gamma$ a second time, directly from the equations of Bhati *et al.*, arXiv:2411.13866, and compares it with the main code.
- `code/identity_check.py d:cc-pvdz` tests the curvature identity for ammonia with the curl calculated from its definition.
- `code/london_g.py` is an independent calculation of the total $g$ factor, based on London orbitals. The option `T` first tests the exact sum rule for a displacement of the whole molecule.

## Time and memory

On two processor cores the model calculations take seconds to minutes, and ammonia and methane take one to six minutes. PF3 takes about 10 to 20 minutes per run and up to about 4 GB of memory. The anharmonic force field of PF3 is stored in `data/`; `code/pf3_anharmonic_points.py` recalculates it.

## Acknowledgment

The code was written with the assistance of Claude (Anthropic), as stated in the paper. The author takes full responsibility for it.

## License

MIT, see `LICENSE`.

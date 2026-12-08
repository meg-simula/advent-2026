# Daversin-Catty et al., ACM Trans Math Softw 2021

*Abstractions and automated algorithms for mixed domain finite element
methods.* [doi:10.1145/3471138](https://doi.org/10.1145/3471138) · arXiv 1911.01166 v1

## The video

**Question:** *How to simulate systems coupled across both?*

1. **"Lines meet at points."** · three 1D meshes meeting at a junction point
2. **"Surfaces meet along lines."** · three triangulated surfaces sharing a line
3. **"Volumes meet at surfaces."** · two tetrahedral meshes sharing a face
4. **"Mixed-dimensional problems couple two meshes, one lower-dimensional (codimension-1)."** · the three side by side, each meeting place coloured by its dimension
5. **Question card**
6. **"In code, the lower-dimensional mesh is a view of the parent's facets."** · the mixed-dimensional lines of the paper's Poisson example (`Poisson/poisson_lm_3D.py`): `MeshView.create`, `MixedFunctionSpace`, the coupled form, `solve`
7. **"A mesh and a submesh of its facets"** · the paper's Example 1: a 2 × 2 unit square mesh and the line x = 0.5, with the vertex and cell maps
8. **"Each submesh cell knows its parent facet"** · submesh cell → facet → the two cells on it
9. **"Local tensors for a cell and the line"** · one cell's element tensor and one submesh cell's tensor, rows and columns labelled by dof
10. **"Added, cell by cell, into one block matrix"** · the 8 cell and 2 submesh-cell tensors added at their dofs, ending in [A B; Bᵀ 0] (test functions v and η, as in the paper; the code calls η `e`)
11. **"The same framework runs cells and their membranes."** · examples from later doors that run on this mixed-dimensional FEniCS, each membrane outlined: nine axons (KNP-EMI, the door on 17 Dec), a dendritic spine and a mitochondrion (SMART, the door on 9 Dec)
12. **Tools** and 13. **Paper**

The opening meshes are new drawings; the code is the published script, trimmed
with "…"; every number in the assembly cards is a real partial sum, with
arrows, highlights and pacing schematic. About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (Fig. 2's maps, the assembled blocks and the convergence rates) before the paper.

## Reproduce

```
doors/37-mixed-dimensional/run.sh poisson Poisson/poisson_lm_3D.py
doors/37-mixed-dimensional/run.sh brinkman Stokes-Brinkman/stokes-brinkman.py
doors/37-mixed-dimensional/run.sh knpemi KNPEMI/KNPEMI.py
doors/37-mixed-dimensional/run_data.sh            # assembly data for the cards
doors/37-mixed-dimensional/make_video.sh
```

All on a workstation, one core each, about a minute per script.

## Checked against the paper

Figure numbers are the arXiv version's.

| Script | Setting | Wall | Peak | Ours (least-squares rates) | Paper |
|---|---|---|---|---|---|
| `Poisson/poisson_lm_3D.py` | unit cube n = 2..32, P1, multiplier on the midplane | 64 s | 3.2 GB | u: L² 2.00, H¹ 1.00 | Fig. 8b: 2, 1 |
| `Stokes-Brinkman/stokes-brinkman.py` | k = 1 (P2-P1-P1), n = 16..128, direct | 42 s | 1.0 GB | u 2.99 / 1.99, p 2.00 / 1.00 | Fig. 9a: 2.99 / 1.99, 2 / 1 |
| `configs/stokes-brinkman-k2.py` | k = 2 (P3-P2-P2) | 78 s | 2.9 GB | u 3.97 / 2.99, p 2.98 / 2.00 | Fig. 9c: 3.98 / 2.99, 2.98 / 2 |
| `KNPEMI/KNPEMI.py` | l = 1, n = 8..64 | 75 s | 0.4 GB | Na_e, Na_i 1.98 / 0.99; φ_e 1.96 / 0.97; φ_i 1.94 / 0.98 | Fig. 13: the same |
| `configs/KNPEMI-l2.py` | l = 2 | 89 s | 2.2 GB | Na_e 2.97 / 1.98; Na_i 2.99 / 1.99; φ_e 2.99 / 1.97; φ_i 2.90 / 1.98 | Fig. 13: the same |
| `Stokes-Traction/stokes_traction_bcs.py` | channel 10 x 5, 80 x 20, P2-P1, multipliers on the inlet and outlet | 15 s | 0.2 GB | Poiseuille everywhere: v_x 0 … 2500 … 0, v_y = 0 at inlet, middle and outlet; multipliers ±1.2 | Fig. 11 |
| `Stokes-Traction/stokes_no_traction_bcs.py` | the same, standard conditions | < 15 s | — | v_y up to ±435 at the inlet and outlet (flow bends in and out), v_x up to 2630 mid-channel | Fig. 11 |

- **Rates:** least-squares slopes over all resolutions, as the paper's legend rates; all 16 KNP-EMI values and the Poisson and Stokes–Brinkman ones agree to two decimals, except the k = 2 velocity L² rate, 3.97 against 3.98.
- **Poisson multiplier:** about 1e-10 everywhere; the exact solution already equals c on the midplane, so the constraint needs no force.
- **Not re-run:** the paper's preconditioned MinRes columns (Fig. 9b, d) are not in the published script.
- **Assembly:** the submesh's vertex and cell maps equal Fig. 2 (1, 4, 7 and 4, 11); the local tensors summed at their dofs equal the assembled blocks exactly (difference 0.0), Bᵀ equals B transposed, and the animation's last partial sum equals FEniCS's 12 × 12 matrix (before boundary conditions); each submesh cell's tensor through its two cells has two nonzero rows, the line mass matrix [1/6, 1/12; 1/12, 1/6], as in Fig. 6.

## Code and data

- **Code:** [github.com/cdaversin/mixed-dimensional-examples](https://github.com/cdaversin/mixed-dimensional-examples), tag v2019.1 = `d3b0040` (2019-11-01; the paper's [Zenodo 3525001](https://doi.org/10.5281/zenodo.3525001)); folders Poisson, Stokes-Brinkman, Stokes-Traction, KNPEMI
- **Environment:** `ceciledc/fenics_mixed_dimensional:v2019.1`, the paper's ref. [16], pinned by digest; `run.sh` runs it with network off, one CPU, 6 GB cap
- **Data:** none; the scripts build their meshes. `md_data.py` (via `run_data.sh`) computes the paper's Example 1 on UnitSquareMesh(2, 2) with the line x = 0.5 as a MeshView: meshes, maps, dof maps, every local tensor and the assembled blocks
- **Changes to the published code:** none; `configs/` holds copies that only raise the polynomial order (marked `xmas:`)
- **Paper figures:** none used (arXiv's non-exclusive licence grants no reuse; the ACM version is copyrighted); the cards are new drawings, inspired by Figs. 2 and 4–6
- **Runs:**

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| the seven scripts above | workstation | under 90 s each | 1 | 0.2–3.2 GB |

- **Video:** `make_video.sh` runs the re-runs, `run_data.sh` and the card scripts (`md_codim_frames.py`, `md_assembly_frames.py`, `md_builton_frames.py`, merged by `merge_frames.py`), then composes `video.yml` with `render/compose_door.py`

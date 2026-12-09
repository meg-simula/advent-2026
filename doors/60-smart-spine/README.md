# Francis et al., Nat Comput Sci 2024 (SMART)

*Spatial modeling algorithms for reactions and transport in biological cells.*
[doi:10.1038/s43588-024-00745-x](https://doi.org/10.1038/s43588-024-00745-x)

## The video

**Question:** *How to simulate a reaction network inside a real cell?*

1. **"Subcellular signaling, as in this dendritic spine, relies on molecular reactions and transport."** · the EM-derived spine mesh, turning
2. **Question card**
3. **"SMART: species, reactions and compartments, in Python …"** · the example's own code, abridged
4. **"… assembled and solved"** · the mixed-dimensional equations: volume, boundary, surface (Fig. 2c, with the surface species written v_j^q inside the surface gradient, where the figure prints v^q)
5. **"A voltage pulse lets calcium in"** · where calcium enters (the run's VSCC and NMDAR markers), the input V_m(t) as an inset
6. **"Calcium rises mostly in the spine head"** · the computed cytosolic Ca²⁺, volume-rendered, the spine apparatus by its own Ca²⁺
7. **"The same framework, in a mitochondrion making ATP"** · the published mitochondrion mesh, cut open
8. **"The same proteins, placed two ways"** · the same cut twice, ATP synthase and ANTs uniform or in the cristae only: matrix and IMS ATP
9. **"In the cristae, the ATP around it dips less"** · the cytosolic ATP of both runs over 100 ms, with how far each dips (the model's cytosol is the volume immediately around the mitochondrion, Methods)
10. **Tools** and 11. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"Calcium in the spine head and the shaft"** (Ca²⁺ traces, head against shaft, as Fig. 4d) and **"Checked against the paper"** before the paper.

## Reproduce

```
doors/60-smart-spine/run.sh 0.0002 coarser          # the video's spine run, ~30 min
doors/60-smart-spine/run.sh 0.001 coarser           # notebook default, ~6 min
# on eX3, after ex3/setup.sbatch:
sbatch --export=ALL,CASE=uniform ex3/mito.sbatch    # ~9 h
sbatch --export=ALL,CASE=cristae ex3/mito.sbatch    # ~7.5 h
doors/60-smart-spine/make_video.sh                  # or ex3/render.sbatch
```

All serial: the spine on a workstation (the example has no MPI parallelism),
the two mitochondrion runs on eX3, one core each.

## Checked against the paper

- **Spine, dt = 1 ms:** the spine-averaged cytosolic Ca²⁺ peaks at 1.97 µM at t = 1 ms, back to 0.09 µM at 25 ms. The printed Ca²⁺ integral is 0.013676 µM·s at dt = 0.2 ms and 0.0137 at 1 ms, consistent with the paper's convergence for dt between 0.25 and 2 ms (Fig. 4, Supplementary Fig. 1).
- **Spine, the video's run (dt = 0.2 ms):** volume averages over the authors' head box (z > 0.2 µm) and shaft box (z < −0.4 µm). Cytosolic Ca²⁺ in the head peaks at 4.72 µM at 1.0 ms (the paper: "approaches 5 µM"); spine-apparatus Ca²⁺ at 25 ms is 69.9 µM in the head and 61.2 µM in the shaft, against about 68.5 and 61 µM in Fig. 4d (read from the plot). Ca²⁺ is higher in the head than in the shaft, as in Fig. 4.
- **Mitochondrion,** against Fig. 5d,e (paper values read from the plots' pixels, ±0.0003 mM):

| | uniform | cristae only | paper (uniform / cristae) |
|---|---|---|---|
| mean IMS ATP, lowest | 0.219 mM at 2.2 ms | 0.2175 mM at 2.2 ms | ≈ 0.219 / 0.218 at ≈ 2 ms |
| mean IMS ATP at 40 / 100 ms | 0.327 / 0.335 | 0.328 / 0.337 | ≈ 0.327 / 0.335, 0.328 / 0.336 |
| cytosolic ATP, lowest | 0.3119 mM at 13.7 ms (−13.1 µM) | 0.3130 mM at 16.7 ms (−12.0 µM) | ≈ 0.3115 at 14 ms / 0.3127 at 16 ms |

In the cristae the cytosolic ATP dips less and later ("energy buffering",
Results), as in the paper.

## Code and data

- **Code:** the paper's example code, `RangamaniLabUCSD/smart-comp-sci` tag `v1.0.0` = [Zenodo 11268945](https://doi.org/10.5281/zenodo.11268945) (commit `d9f8ab7`, 2024-05-23; CC BY-SA 4.0), `scripts/main.py dendritic-spine` and `main.py mito`. SMART itself is LGPL-3.0
- **Environment:** `ghcr.io/rangamanilabucsd/smart:v2.2.1` (built 2024-05-23, DOLFIN 2019.2.0.dev0) + the patch below (`Dockerfile`); on eX3 the same image by digest with Apptainer
- **Data:** the paper's mesh record, [Zenodo 10480304](https://doi.org/10.5281/zenodo.10480304): the coarser spine mesh `1spine_PM10_PSD11_ERM12_cyto1_ER2_coarser.xml` (106,979 tetrahedra) and `mito1_mesh.xml` + `mito1_curvature.xml` (214,168 tetrahedra, 325,819 unknowns)
- **Changes to the published code:**
    1. SMART 2.2.1 instead of 2.1.7 (pinned in `scripts/requirements-ex3.txt`), which lacks the example code's API
    2. `patches/smart-2.2.1-sym_expr-type.patch`: one upstream line (SMART commit `0a3a1df`, released in 2.2.3) so the time-dependent fluxes stay sympy expressions; on eX3 the same line in a bound copy of `smart/model_assembly.py`
    3. `run.sh` starts Xvfb before the MPI job, as the example's own Xvfb kept `mpirun` from returning, and checks for the final outputs
    4. the mitochondrion runs set the script's `final_t` to 0.1 s (the paper's figures show 100 ms)
- **Runs:**

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| spine, dt = 0.2 ms, 125 steps (the video's) | workstation | 1733 s | 1 | 0.42 GB |
| spine, dt = 1 ms / 5 ms | workstation | 339 s / 107 s | 1 | 0.42 GB |
| mitochondrion, uniform / cristae only, 115 steps | eX3 | 9.1 h / 7.5 h | 1 | 1.9 / 1.6 GB |

- **Video:** `make_video.sh` runs `smart_frames.py` (frames and the carousel's traces), then composes `video.yml` with `render/compose_door.py`

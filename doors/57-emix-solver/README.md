# Benedusi et al., SIAM J Sci Comput 2024

*Scalable approximation and solvers for ionic electrodiffusion in cellular
geometries.* [doi:10.1137/24M1644717](https://doi.org/10.1137/24M1644717)

## The video

**Question card** (a statement): *Each time step involves solving for millions of unknowns, up to a hundred million*

1. **"Brain tissue cell by cell: three neurons, four astrocytes and the extracellular space around them, from a rat cortex."** · the cells turning inside the block's outer mesh, with the data credits
2. **Question card**
3. **"Solver scalability is key: 6.7 million unknowns, about 4 iterations per time step."** · the neurons firing over 5 ms (membrane potential), with counters of the unknowns and the solver iterations per step
4. **"A cut through the middle of the tissue."** · the plane in 3D, then the cut flat
5. **"Extracellular potential, potassium and sodium change too."** · four panels on the cut over 5 ms: extracellular potential (relative to its mean over the cut, labelled "− mean"), extracellular K⁺, intracellular Na⁺ and K⁺
6. **"From thousands to millions of unknowns, the iterations per step stay low."** · iterations per step against unknowns for every model re-run
7. **Tools** and 8. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (unknowns and iterations per step for Model D, unknowns for Models C and B) before the paper.

## Reproduce

```
doors/57-emix-solver/run.sh model_A 4
doors/57-emix-solver/run.sh model_A_d3 4
# Models B-D on eX3 (after ex3/setup.sbatch): ex3/run.sbatch with configs/model_*_video.py, model_B_200ms.py
doors/57-emix-solver/make_video.sh
```

Model A runs on a workstation in a few minutes (4 ranks). Models C and D need
more than the workstation's 12 GB cap and ran on eX3: Model D 43 min on 32
ranks, Model B over 200 ms 8 h on 64 ranks.

## Checked against the paper

| | Ours | Paper |
|---|---|---|
| Model D: unknowns, iterations per step | 6.67 M, 4.2 (100 steps, 32 cores) | N = 6.7 M, 4.0 (Table 4: 10 steps, 128 cores; 3.9 on 256) |
| Model B: unknowns, iterations per step (30-step check, the paper's source strength) | 5,340,924, 4.8 | about 5.3 M, 5.0–5.1 (Fig. 6c) |
| Model B: K⁺ next to the far-left membrane at 2 / 198 ms (Fig. 2f, at the point marked in Fig. 2c; our 200 ms run, source halved) | 13.5 / 11.5 mM | ≈ 12.5 (peak ≈ 12.8) / 11.7 mM |
| Model B: the astrocyte's membrane potential (200 ms run) | −67.7 → −57.3 mV by 18 ms (−59.5 mV at 198 ms) | not shown |
| Model B: astrocyte K⁺ uptake (200 ms run) | 1.4 of 166 fmol injected (< 1 %) by 200 ms; [K⁺]i 125 → 125.14 mM on average (at most 125.38) | Fig. 2c–d scale 125.1–125.4 |

- The 200 ms Model B run uses half the paper's source strength: at full strength [K⁺]e rose to 19.7 mM against the paper's "approximately 10 mM". The 30-step check and the video's chart use the paper's strength.
- In Model D the potentials are fixed only up to a common constant (Neumann conditions), which drifts in the solver's output (0 → −42 mV at 2 ms → +4.6 mV at 5 ms), while the extracellular potential varies by at most 0.13 mV over the cut; the video shows it relative to its mean over the cut.

## Code and data

- **Code:** EMIx, [Zenodo 10790439](https://doi.org/10.5281/zenodo.10790439) (`pietrobe/EMIx-KNPEMI0.1` @ `8a77492`, 2024-03-06), unpacked to `external/emix-knpemi-zenodo/` by `run.sh`; benchmarks `benchmarks/model_{A,B,C,D}.py`
- **Environment:** `Dockerfile`: the README's `ghcr.io/scientificcomputing/fenics:2023-11-15` (by digest; DOLFIN 2019.2.0.dev0) + multiphenics @ `7b23c85` (the last legacy version, LGPL-3.0), EMIx on `PYTHONPATH`; on eX3 the same image with Apptainer (`ex3/setup.sbatch`), MPICH ranks launched with `-launcher fork`
- **Data:** the same record's `geometries.zip` (3 GB; 9.4 GB unpacked) for Models B–D; Model D's cells from Calì et al., Progress in Neurobiology, 2019, meshed with Ultraliser (Abdellah et al., 2022; [Zenodo 7105941](https://doi.org/10.5281/zenodo.7105941)); Model A meshes ship with the code
- **Changes to the published code:**
    - Models A, C and D: none; `configs/` copies switch on field output (`save_xdmf_files=True`) or set the number of steps
    - Model B (`configs/model_B_200ms.py`): the published `model_B.py` stops at its first line of sources; the copy imports dolfin's Expression, sets the sources' time and puts them in the ion dictionaries the forms use, with the paper's signs (f_e,Na = −1, f_e,K = +1 for x < 0, t ≤ 2 ms; the script has +1 for both); the source is halved (±0.5, see above)
- **Runs:**

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| Model A, 2D as published (4,612 unknowns; 2.3 iterations/step) | workstation | 96 s | 4 | 1.4 GB |
| Model A, 3D (`configs/model_A_d3.py`, 39,452 unknowns; 2.35 iterations/step) | workstation | 224 s | 4 | 1.1 GB |
| Models D / C, as published | workstation | out of memory after 139 s / 305 and 624 s | 8 / 8 and 4 | 12 GB |
| Model D, 100 steps with field output (6.67 M unknowns) | eX3 | 43 min | 32 | 62 GB |
| Model C with field output (2.0 M unknowns; 3.7 iterations/step) | eX3 | | | |
| Model B check, 30 steps (5,340,924 unknowns) | eX3 | ~15 s per step | 64 | 66 GB |
| Model B, 200 ms (2,000 steps of 0.1 ms; 1.08 iterations/step) | eX3 | 7 h 52 min | 64 | 82 GB |

- **Video:** on eX3, `extract_membrane.py` (Model D: 862,464 membrane triangles, 101 steps, −83 to +52 mV), `extract_slice.py` (every field on the middle cut) and `extract_boundary.py` (the block's outer surface) reduce Model D, and `extract_membrane.py`, `extract_astrocyte.py` and `k_budget.py` Model B; `make_video.sh` runs `emix_frames.py` (cells, fire, plane, fields, chart), then composes `video.yml` with `render/compose_door.py`

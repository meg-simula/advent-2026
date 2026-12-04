# Causemann et al., Fluids Barriers CNS 2022

*Human intracranial pulsatility during the cardiac cycle: a computational
modelling framework.* [doi:10.1186/s12987-022-00376-2](https://doi.org/10.1186/s12987-022-00376-2)

## The video

**Question:** *As blood flows into the brain, where do the brain tissue and cerebrospinal fluid go?*

1. **"The living brain is never still."** · the head mesh turning, then the midline cut with brain tissue, ventricles and subarachnoid space, labelled
2. **Question card**
3. **"The brain shifts, downwards and backwards."** · the computed displacement over one heartbeat (colour scale 0–0.22 mm; at most 0.19 mm on the half shown, 0.235 mm anywhere), with arrows ×60
4. **"The intracranial pressure rises. Even small differences induce flow."** · the pressure relative to its mean and the CSF flow in the ventricles
5. **"The poroelastic brain and viscous fluid are coupled."** · the Biot and Stokes equations
6. **"Blood in, cerebrospinal fluid out."** · net blood inflow (arterial inflow minus venous outflow, the model's driver), ventricle pressure (4.5 → 8.4 mmHg) and CSF outflow to the spinal canal over the heartbeat
7. **Tools** and 8. **Paper**

About 30 s, 4:5, from the fine-mesh run.

## The carousel

The video cards, plus **"Checked against the paper"** (ventricle pressure, displacement, spinal stroke volume and aqueduct flow, below) before the paper.

## Reproduce

```
doors/43-intracranial-pulsatility/run.sh coarseBrainMesh standardNt240ooc 8
doors/43-intracranial-pulsatility/postprocess.sh coarseBrainMesh standardNt240ooc 4
# fine mesh on eX3 (after ex3/setup.sbatch): ex3/run.sbatch, 64 ranks, ~4.5 h
RUN=results/<mesh>_<config> doors/43-intracranial-pulsatility/make_video.sh
```

The coarse mesh runs on a workstation in about 8 min (8 MPI ranks), the fine
mesh on eX3 in about 4 h with post-processing; frames on a workstation or with
`ex3/render.sbatch`.

## Checked against the paper

| Quantity | Coarse mesh (70,719 cells) | Fine mesh | Paper (fine mesh) |
|---|---|---|---|
| Lateral-ventricle pressure min → max | 4.53 → 8.40 mmHg | 4.53 → 8.40 mmHg | 4.5 → 8.4 mmHg |
| Max tissue displacement | 0.222 mm (√ of the script's `max_displacement`) | 0.235 mm | 0.22 mm |
| Spinal stroke volume / peak | 0.82 ml | 0.82 ml / 5.9 ml/s | 0.8 ml / ~6 ml/s |
| Aqueduct peak flow / stroke volume | 0.055 ml/s / 0.012 ml | 0.060 ml/s / 12.8 µl | 0.07 ml/s / 13 µl |
| Tissue fluid speed, peak | | 1.93 µm/s, just above | < 1.9 µm/s |
| Peak transmantle pressure gradient (LV → SAS) | 0.135 mmHg/m | 0.12 mmHg/m | 0.18 mmHg/m |

- Pressures at 133.32 Pa per mmHg. The authors' post-processing scripts (`pressurePlots.py`, `extractPressureData.py`) divide by 132.32, so their `pressure_key_quantities.yml` reads 0.76 % higher (fine mesh 4.56 → 8.46 mmHg, coarse 4.57 → 8.46; gradients 0.1225 and 0.1364 mmHg/m).
- The coarse mesh reproduces the headline numbers (pressure, displacement); the finer-scale quantities are 20–25 % low on it. The fine mesh brings the aqueduct flow close; the transmantle gradient stays low, likely because of our 80 steps per beat against the paper's 320.

## Code and data

- **Code:** [Zenodo 6553790](https://doi.org/10.5281/zenodo.6553790) (`intracranial_pulsation.zip`, 2022-05-18), in `external/intracranial-pulsation-zenodo/brain-pulsation-release/`; the Snakefile's `runBrainSim` rule and post-processing rules, run by `run.sh` and `postprocess.sh` with `srun` → `mpirun` and `singularity exec` → `docker run --network none`
- **Environment:** the Snakefile's image `docker://mcause/brainsim:openblas`, pinned by digest (DOLFIN 2019.2.0.dev0, multiphenics, PETSc 3.16, MUMPS 5.4.1, Python 3.6); on eX3 the same image in Apptainer (`ex3/setup.sbatch`)
- **Data:** the coarse, mid and fine brain meshes and the blood inflow data in the record
- **Changes to the published code:** none; `PYTHONPATH=/work` (the `brainpulse` package is not installed in the image) and `MUMPS_OOC_TMPDIR`; `displacementPlots.py` runs without `xvfb-run` (it hangs at exit). Config only, in `configs/`:
    - `standardNt240ooc.yml` · the release's `standardNt240.yml` with `OOC : True` (MUMPS out-of-core, the authors' own option); in-core the coarse run was killed at the 12 GB cap
    - `smoke10.yml`, `smoke10ooc.yml` · 10 steps, for a first test
- **Runs** (240 steps = 3 heartbeats; the paper used 320 steps per beat):

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| Coarse, 240 steps, out-of-core | workstation | 469 s (~1.7 s per step) | 8 MPI ranks | 11.75 GB |
| Coarse post-processing (pressure, flow, displacement) | workstation | ~5.5 min | 4 ranks | 1.2 GB |
| Fine (4.5 M cells, 21.3 M unknowns), 240 steps | eX3 | 3 h 02 min (factorisation 87 min, then ~20 s per step); 4 h 16 min with post-processing and `extract_views.py` | 64 MPI ranks | ~1.65 TB |

- **Outputs:** `results/<mesh>_<config>/results.xdmf` (tissue displacement `d`, CSF velocity `u`, CSF pressure `pF`, pore pressure `pP`, total pressure `phi`) and the authors' plots and time series; of the fine run only `views.npz` (314 MB) is copied back
- **Video:** `make_video.sh` runs `extract_views.py` (surfaces, cuts and fields of the last beat, any mesh) and `cranial_frames.py` (head, brain, ventricles), then composes `video.yml` with `render/compose_door.py`

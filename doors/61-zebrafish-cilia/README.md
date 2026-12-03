# Herlyng et al., Fluids Barriers CNS 2025

*Advection versus diffusion in brain ventricular transport.*
[doi:10.1186/s12987-025-00692-3](https://doi.org/10.1186/s12987-025-00692-3)

## The video

**Questions:** *The dorsal cilia stop beating. What happens to the flow?* and
*Molecules are released in the middle ventricle. Where do they go?*

1. **"Cilia are tiny hairs on the surface of cells. They beat in waves and induce flow."** · an illustration of beating cilia, labelled as such
2. **"In the model, the cilia along the brain ventricle walls induce force and the heartbeat adds a pulsating pressure."** · the paper's ventricle mesh turning, the cilia regions marked by the solver's own tests
3. **Question card** · the dorsal cilia stop
4. All cilia and no dorsal cilia side by side · streamlines of the computed flow over one heartbeat (450 ms, slowed down 10×), coloured by speed, one scale for both
5. **Question card** · molecules released in the middle ventricle
6. Where the molecules go · the concentration over 1,900 heartbeats (about 14 min) in 6 s, both runs: above 0.25 solid, above 0.10 faint (the paper's thresholds: 0.25 in the middle ventricle, ROIs 2–4; 0.10 in the anterior and posterior ventricles, ROIs 5 and 6)
7. **"Without them, less reaches the middle and anterior ventricles; more reaches the posterior one, sooner."** · mean concentration in ROI 4 (the whole middle ventricle), ROI 5 (anterior) and ROI 6 (posterior) over time, both runs (as the paper's Fig. 5c)
8. **Tools** and 9. **Paper**

About 29 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (peak flow speeds and mean concentrations at 14 min, below) before the paper.

## Reproduce

```
# on eX3, from the door folder:
nohup ex3/build_env.sh > ex3/build_env.log 2>&1 < /dev/null &   # conda env from ex3/zebrafish-explicit.txt
sbatch ex3/flow.sbatch           # flow, all cilia (0) and no dorsal cilia (2)
sbatch ex3/transport.sbatch      # transport, both scenarios, on the flow checkpoints
python extract_conc.py <concentration.bp> results/conc_<case>.npz   # per run, on eX3
# then copy the flow fields, the transport ROI data and results/conc_*.npz back,
# and on the workstation (zebrafish env):
python roi_means.py              # results/roi_means.npz and .json
doors/61-zebrafish-cilia/make_video.sh
```

On eX3 the flow takes 6.5 min for both scenarios on 8 cores, the transport
about 7 h per scenario on 32 cores. On a workstation the flow solve does not
fit in 22 GB; the frames and video take about 6 min.

## Checked against the paper

| | Ours | Paper |
|---|---|---|
| Peak flow speed, all cilia | 27.9 µm/s | 27.9 µm/s |
| Peak flow speed, no dorsal cilia | 7.9 µm/s | 7.9 µm/s |
| Mean concentration at 14 min, all cilia, ROIs 2 / 3 / 4 / 5 / 6 | 0.81 / 0.77 / 0.87 / 0.61 / 0.39 | 0.80 / 0.76 / 0.86 / 0.60 / 0.38 |

- Without the dorsal cilia there is less in ROIs 2–5 (e.g. 0.52 vs 0.81 in ROI 2) and more, sooner, in ROI 6 (0.48 vs 0.39; its threshold reached at 267 vs 324 s), as in the paper's Fig. 5c.
- In the authors' code ROI 4 is the whole middle ventricle (ROIs 1–3 lie inside it, ROI 1 being the release site), ROI 5 the anterior and ROI 6 the posterior ventricle. Thresholds as in the paper (Figs. 2h, 4b): 0.25 for ROIs 2–4, 0.10 for ROIs 5 and 6.

## Code and data

- **Code:** [github.com/hherlyng/zebrafish-cilia-csf](https://github.com/hherlyng/zebrafish-cilia-csf) @ f408e72 (2025-10-02; MIT; [Zenodo 15194757](https://doi.org/10.5281/zenodo.15194757)), in `external/zebrafish-cilia-csf`: `simulate_flow.py` (model C: cilia and cardiac pulsation, one cardiac cycle at 2.22 Hz, direct MUMPS) and `simulate_transport.py` (Dendra2, 1,900 cardiac cycles, 20 steps each, DG2, 1.4 M dofs)
- **Environment:** conda env with DOLFINx 0.9.0, PETSc 3.22.3, MPICH 4.3.1 (`envspec/zebrafish.yml`); on eX3 the same stack from an explicit package list (`ex3/zebrafish-explicit.txt`)
- **Data:** the repository's original ventricle mesh (`geometries/`)
- **Changes to the published code** (output only, no change to the models):
    - flow: velocity output and checkpoints switched on (the transport reads them); `ZFISH_SOLVER=iterative` selects the authors' iterative option (`patches/zebrafish-f408e72-enable-output.patch`)
    - transport: the mean concentration per ROI, and the concentration field at the end of every 10th cycle (`patches/zebrafish-f408e72-transport-output.patch`)
- **Runs** (Slurm on eX3 schedules cores only, so the core count is what protects the memory, about 7.8 GB per thread):

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| flow, all cilia and no dorsal cilia (`ex3/flow.sbatch`) | eX3 | 6.5 min | 8 | 38.7 GB |
| transport, Dendra2, both scenarios (`ex3/transport.sbatch`; 15 GB output each) | eX3 | 6 h 54 min each | 32 each | |
| flow, direct and iterative (`run_flow.sh`) | workstation | stopped at the 22 GB cap | 1–4 | >20 GB |

- **Video:** `make_video.sh` runs `cilia_illustration.py` (card 1), `flow_frames.py` (mesh, regions, flow) and `conc_frames.py` (concentration, from `results/conc_*.npz` and `roi_means.py`'s ROI means), then composes `video.yml` with `render/compose_door.py`

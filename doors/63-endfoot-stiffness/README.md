# Causemann et al., PNAS 2026

*Stretch and flow at the gliovascular interface: High-fidelity modeling of
astrocyte endfeet.* [doi:10.1073/pnas.2517059123](https://doi.org/10.1073/pnas.2517059123)

## The video

**Question:** *The perivascular space stiffens. What happens to the flow?*

1. **"Astrocyte endfeet wrap the brain's blood vessels, forming perivascular spaces."** · the EM section, the segmented cells, then the mesh (IARPA MICrONS)
2. **"Each heartbeat moves fluid through these spaces and the tissue around them."** · streamlines of the computed flux over one beat, coloured by speed; displacement ×20, as stated on screen
3. **"Fluid crosses mainly through gaps between endfeet."** · the model cut at the Fig. 2H plane, zooming in to one endfoot gap
4. **Question card**
5. **Normal, 4× and 8× stiffer side by side** · one heartbeat slowed 66×: streamlines of the flux in the gap, an arrow below each for the total flow through all endfoot gaps at that moment (it reverses within each beat; over a beat it nets to about zero)
6. **"Changes in stiffness alter the flow dynamics and directionality."** · the three panels at peak dilation
7. **"Flow out of the endfoot gaps"** · the paper's gap-flow measure over the last beat, three cases on one scale; above the dashed line out of the PVS into the extracellular space (the code's `endfeet_gap_flow` counts flow into the PVS as positive; its sign is flipped)
8. **Tools** and 9. **Paper**

About 30 s, 4:5; 16:9 too.

## The carousel

The video cards, plus **"Checked against the paper"** (peak gap flow, PVS flow speed at 8× vs normal; below) before the paper.

## Reproduce

```
# on eX3, in the paper's code record, with ex3/runsim.sbatch copied in as xmas_runsim.sbatch:
sbatch --export=ALL,SIM=cardiac-closed xmas_runsim.sbatch
sbatch --export=ALL,SIM=cardiac-closed-stiff-PVSx4 xmas_runsim.sbatch
sbatch --export=ALL,SIM=cardiac-closed-stiff-PVSx8 xmas_runsim.sbatch
# then ex3/flow_metrics.sbatch per case; copy the mesh, the video regions,
# the baseline's flux over the last beat and the flow metrics to results/, then:
doors/63-endfoot-stiffness/make_video.sh          # or: make_video.sh 16x9
```

Each simulation takes about 30 min on 48 MPI ranks (about 600 GB); the frames and video take a few minutes.

## Checked against the paper

| | Ours | Paper |
|---|---|---|
| Peak flow through the endfoot gaps, baseline, over the three beats (last beat: 27.8) | 29.1 µm³/s | 29 µm³/s |
| Gap flow over the last beat: baseline / 4× / 8× | ±27 / ±6.5 / ±21 µm³/s | 4×: "(almost) no fluid exchange" |
| 8× stiffer vs baseline, all 90 steps (`flow_metrics.py`) | PVS mean speed peaks 59 % lower; gap flow peaks 27 % lower and its 3-beat mean changes sign; membrane flow peaks 78 % lower; endfoot mean speed ×2.4 | "PVS stiffening reverses the PVS volume, pressure, and flow dynamics across the cardiac cycle" |

- Over the last beat the vessel wall moves as −c_dir·A·sin(2πft) (c_dir pointing to the centreline), so the dilation peaks at 0.25 of each beat.
- At peak dilation the baseline PVS pushes fluid out through the endfoot gaps (mean upward flux in the gap +1.3 µm/s in the Fig. 2H plane) and the 8× stiffer one draws it in (−1.6 µm/s); both swap at peak constriction.
- At 4× the gap flow is still outwards at peak dilation (+5.7 µm³/s): far less exchange, though not quite the paper's "(almost) no fluid exchange".

## Code and data

- **Code:** the paper's code record, [Zenodo 15303023](https://doi.org/10.5281/zenodo.15303023) (MIT; `runEndfeetSimFlux.py`, the stiffness configs, `flow_metrics.py`, the extract scripts), with the segmented surfaces and the EM volume
- **Environment:** the authors' environment on eX3 (FEniCS, direct MUMPS with block low-rank compression); frames with PyVista and meshio
- **Data:** the paper's `artnew` mesh (1.43 M tetrahedra, 12,954,440 unknowns), made with fTetWild from the IARPA MICrONS reconstruction (microns-explorer.org)
- **Changes to the published code:** none; the driver runs as published (`runEndfeetSimFlux.py -c <sim> -m artnew`), and `ex3/runsim.sbatch` and `ex3/flow_metrics.sbatch` size the jobs
- **Runs:** 90 steps = 3 heartbeats; the cases differ only in the PVS Young's modulus (`material_parameters.pvs.E`), as in the paper's Fig. 3; 11–15 GB of fields per run

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| baseline, E = 150 Pa | eX3 | 28 min | 48 ranks (a whole node) | 596 GB |
| 4× / 8× stiffer, E = 600 / 1200 Pa | eX3 | – / 31 min | 48 ranks × 2 cores | – / 616 GB |
| flow metrics (`flow_metrics.py`) | eX3 | 3.5 min (baseline), 10 min (8×) | | |

- **Video:** `make_video.sh` runs `opening.py` (EM, cells, mesh, zoom), `streamlines3d.py` (card 2) and `gap_flow.py` (the gap panels and traces), then composes `video.yml` with `render/compose_door.py`

# Daversin-Catty et al., PLOS ONE 2020

*The mechanisms behind perivascular fluid flow.*
[doi:10.1371/journal.pone.0244442](https://doi.org/10.1371/journal.pone.0244442)

## The video

**Question:** *The artery expands and contracts with each heartbeat. How does that affect the surrounding fluid?*

1. **"Brain arteries are surrounded by a thin, fluid-filled space: the perivascular space."** · the PVS's outer wall with its mesh around the artery (AneuriskWeb C0075, scaled to a mouse)
2. **Question card**
3. **"Time-dependent Stokes flow in the moving space (ALE), P2–P1 finite elements"** · two computed heartbeats slowed down 45×, streamlines coloured by speed, then zoomed in at the bifurcation; the wall's motion as an inset
4. **"With pulsation alone, the particles end where they started; a tiny steady pressure difference carries them along."** · tracers at the bifurcation, both runs side by side, 45 heartbeats (beats 6–45 repeat the last computed one, stated on screen)
5. **"Pulsation alone: back and forth, almost no net flow (< 0.5 µm/s)."** · the net displacement over time (`position.dat`)
6. **"A tiny steady pressure difference, 1.5 mmHg per metre, would add a steady 20–30 µm/s."** · the same with the gradient run added
7. **Tools** and 8. **Paper** (e-mail masked)

About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (the inlet mean velocity over a heartbeat and the net flow of both runs, below) before the paper.

## Reproduce

```
# on eX3, from the door folder with the code cloned into it (conda-forge DOLFIN environment):
sbatch --export=ALL,CASE=gradp0,GRADP=0,CHECK=1 ex3/run.sbatch               # one cycle, timing
sbatch -t 06:00:00 --export=ALL,CASE=gradp0,GRADP=0 ex3/run.sbatch            # ~5 h
sbatch -t 06:00:00 --export=ALL,CASE=gradp0.1995,GRADP=0.1995 ex3/run.sbatch  # ~5 h
sbatch ex3/extract.sbatch                                                     # last cycle -> extract/
# workstation:
(cd doors/33-pvs-mechanisms && python3 particles.py)
doors/33-pvs-mechanisms/make_video.sh
```

Each case takes about 5 h on 32 cores on eX3; the tracers (~2 min) and the
video run on a workstation.

## Checked against the paper

The text outputs (`results/<case>/`, copied back from eX3) against the repo's
own `vavg.dat` and `position.dat`, step by step (499 steps):

| Case | `vavg` max difference | net displacement at 0.5 s | net speed (last two peaks) |
|---|---|---|---|
| gradp0 | 1.6e-4 of its peak | 0.123 µm upstream (published: the same) | 0.009 µm/s upstream (paper: < 0.5 µm/s) |
| gradp0.1995 | 3.4e-4 of its peak | 15.15 µm downstream (published: the same) | 30.7 µm/s downstream (paper: 28 µm/s at the inlet, 20–30 µm/s depending on the location) |

- Signs: `position.dat` and the paper's average normal velocity at the inlet count positive out through the inlet, upstream (the file ends at 0.123 and −15.15 µm); the video's net card counts along the artery towards the outlets (downstream), so it ends at −0.1 and 15.1 µm.
- The published script sets the static gradient to 0.1995 Pa/mm, 1.50 mmHg/m (its comment: "1.5 mmHg"); the paper's text gives 1.46 mmHg/m (0.195 Pa/mm). The published outputs match our 0.1995 run.
- Pulsation alone moves the fluid back and forth by about ±1.3 µm per heartbeat with almost no net flow; the small static gradient adds a steady drift of ~31 µm/s. RMS velocity 30.4 and 47.7 µm/s (the script's output). Mean velocity at the inlet −43 to +222 µm/s over the heartbeat (paper −45 to ~220).
- Tracers (`particles.py`): after 45 heartbeats (beats 6–45 repeat the fifth), the median net displacement per bolus is 0.13 µm (near the inlet) and 0.03 µm (at the bifurcation) with pulsation alone, 139 and 91 µm with the gradient.
- Repeating beat 5: its vertex velocities differ from beat 4's by 2.3 % / 1.6 % RMS at matching phases, as much as beat 4 from beat 3, and the inlet mean velocity repeats to better than 1e-3.

## Code and data

- **Code:** github.com/cdaversin/mechanisms-behind-pvs-flow @ `a6249f5` (2020-06-11; [Zenodo 3890133](https://doi.org/10.5281/zenodo.3890133)), in `external/mechanisms-behind-pvs-flow`; 3D model `3D/script_C0075.py` → `stokes_ale_artery_pvs.py` (Stokes flow in the moving PVS, ALE, P2–P1, one MUMPS solve per step)
- **Environment:** on eX3 a conda-forge environment (DOLFIN 2019.1.0, MUMPS, Open MPI 5); the README's image `quay.io/fenicsproject/dev` runs on a workstation, but serial only (~6.5 min per step)
- **Data:** the repo's mesh `3D/C0075_fine` (174,924 tetrahedra), made by the authors with VMTK from case C0075 of the open Aneurisk dataset; the repo's `vavg.dat` and `position.dat` for the check
- **Changes to the published code:** none to the model; `door_run.py` runs `script_C0075.py` with two lines substituted (`NB_CYCLES`, `GRADP`) and one shim for NumPy 2 (`trapz` renamed `trapezoid`)
- **Runs** (10 Hz travelling wave, 5 cycles, dt 1 ms; `ex3/run.sbatch`, one case per job on its own node):

| Run | Where | Wall time | Cores | Memory |
|---|---|---|---|---|
| `gradp0` (pulsation only) / `gradp0.1995` (plus 0.1995 Pa/mm, 1.5 mmHg/m) | eX3 | 5 h 10 min / 4 h 55 min (34 s per step) | 32 MPI ranks | 17 GB |
| Extraction (`ex3/extract.py`, `extract_full.py`) | eX3 | | | 411 MB per run |
| Tracers (`particles.py`, RK2, 0.25 ms substeps) | workstation | ~2 min | 1 | 0.6 GB |

- **Video:** `make_video.sh` runs `pvs_frames.py` (artery, flow3d, particles, net), then composes `video.yml` with `render/compose_door.py`; on eX3 `ex3/render.sbatch`. VTK's OSMesa build drops translucent surfaces with depth peeling on, so the frames use plain alpha blending.

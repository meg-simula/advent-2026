# Daversin-Catty et al., Front Phys 2022

*Geometrically reduced modelling of pulsatile flow in perivascular networks.*
[doi:10.3389/fphy.2022.882260](https://doi.org/10.3389/fphy.2022.882260)

## The video

**Question:** *Can a network of lines replace this 3D space?*

1. **"Fluid flows in the space around brain arteries."** · streamlines of the computed 3D Stokes flow over one heartbeat, slowed 40× (AneuriskWeb C0075, scaled to a mouse)
2. **Question card**
3. **"A characteristic, nearly parabolic velocity profile in each cross-section away from the branch point"** · five cross-sections coloured by the 3D model's velocity along the vessel, two heartbeats (section 3 sits at the branch point)
4. **"Given that profile, the flux and average pressure along each vessel describe the whole flow."** · the 3D space fades and the computed |flux| colours the network of lines; the prescribed wall motion as an inset
5. **"Close at the inlet and outlets, within about 13 % at the peaks …"** · the flux at the inlet and both outlets, full 3D vs network of lines (inside, near the branch point, the paper finds peak differences up to 33.5 %, Sect. 3.5)
6. **"… at a fraction of the cost."** · seconds per time step on one scale, 181 s against 0.54 s, on one core: "over 100 times faster" (the paper's Table 3 gives ~170×)
7. **Tools** and 8. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"The profile built into the network of lines (dashed), against the full 3D model's"** after card 4 and **"Checked against the paper"** before the paper.

## Reproduce

```
doors/41-reduced-pvs-flow/run.sh script_C12.py       # full run, ~2 h, ~9 GB
doors/41-reduced-pvs-flow/run.sh door_1d.py          # 1D, 4 cycles, ~1 min
doors/41-reduced-pvs-flow/make_video.sh
```

All on a workstation, serial.

## Checked against the paper

Compared as in the authors' notebook (`notebooks/C12.ipynb`, Fig. 6B;
`traces.py`):

| | Full 3D | Network of lines | Difference | Paper |
|---|---|---|---|---|
| Peak \|flux\|, inlet | 1.79 nL/s | 1.56 nL/s | 12.5 % | network 1.5 nL/s (Sect. 3.5) |
| Peak \|flux\|, outlet 1 | 1.43 nL/s | 1.25 nL/s | 12.7 % | 12.7 % at the larger daughter outlet |
| Peak \|flux\|, outlet 2 | 0.84 nL/s | 0.80 nL/s | 4.5 % | |
| Time per step (one core) | 180.8 s | 0.54 s | ~330× (other jobs sharing the processor) | 130.6 s vs 0.76 s, ~170× (Table 3) |
| Memory | 8,828 MB | 140 MB | | 8,874 MB vs 176 MB (Table 3) |

- The network of lines assumes the axial profile in every cross-section (Sect. 2.3, eq. (5): parabolic in r with a logarithmic correction for the annulus).
- Scaled to the same flux, that profile agrees closely with the 3D model's across the gap of section 1 at the peak (t = 150 ms, mean −136 µm/s, gap 23.7–61.1 µm).

## Code and data

- **Code:** [Zenodo 5729484](https://doi.org/10.5281/zenodo.5729484) (`cdaversin/geometrically-reduced-PVS-flow` @ `8e1049f`, 2021-11-26); model C12: `src/3D_to_1D/scripts/script_C12.py` (the 1D model `pvs1D.py`, then the 3D Stokes-ALE reference `stokes_ale_artery_pvs.py`)
- **Environment:** the README's "latest FEniCS Docker container with the last version of meshio and h5py": `quay.io/fenicsproject/dev` pinned by digest (DOLFIN 2019.2.0.dev0, Python 3.6) + meshio 4.4.6 and h5py 3.1.0 (`Dockerfile`); network off, 12 GB cap
- **Data:** the meshes in the record, from case C0075 of the open AneuriskWeb dataset, scaled to a mouse
- **Changes to the published code:** none; `door_1d.py` runs `script_C12.py`'s 1D part for 4 cycles instead of 2 (its first two cycles equal the published run's exactly)
- **Model C12:** bifurcating PVS, pulsatile wall + static pressure gradient, 2 cycles of 0.1 s, dt = 5 ms. The written 3D mesh does not move; the ALE displacement (at most 0.35 µm) is added in the frames
- **Runs** (workstation, serial):

| Run | Size | Wall time | Memory |
|---|---|---|---|
| 1D reduced model, 39 steps | 749 dofs | 30 s (0.54 s per step) | 140 MB |
| 3D Stokes-ALE, 40 steps | 88,074 tetrahedra, 401,156 dofs | 2 h 01 min (180.8 s per step, other jobs sharing the processor) | 8,828 MB |
| `door_1d.py`, 4 cycles | 749 dofs | 41 s | 149 MB |

- **Video:** `make_video.sh` runs `traces.py` (traces and costs) and `pvs_frames.py` (frames), then composes `video.yml` with `render/compose_door.py`

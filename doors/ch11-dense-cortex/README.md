# Herlyng et al., Numerical Analysis and Scientific Computing: an Anthology, 2026

*Computing for Life: Modeling and Simulation of Electrodiffusion in Dense
Reconstructions of Cerebral Tissue.* Springer LNCSE 156,
[doi:10.1007/978-3-032-33428-2_14](https://doi.org/10.1007/978-3-032-33428-2_14)
· [arXiv 2512.03224](https://arxiv.org/abs/2512.03224)

## The video

**Question:** *An axon fires. Where does the potassium go?*

1. **"Dense reconstructions of cortical tissue: nerve and glial cells, separated by the tortuous extracellular space."** · the whole cube revealed (IARPA MICrONS)
2. **Question card**
3. One action potential (5 ms, slowed down 1120×) in a block cut along the axon, the rise in extracellular K⁺ in lime (scale 0–0.15 mM, marked 0.15+: the largest rise is 0.18 mM)
4. **"Into the narrow gap around the axon first. From there it spreads rapidly through the extracellular space."** · the block held at 2.0 ms
5. **"In the astrocyte next to the axon, K⁺ rises too: most in slender processes closest to the neuron."** · the astrocyte at 2.5 ms, turning, its rise in K⁺ in teal (0.4–1.5 µM); under the time: "In the model, over half of this rise happens even without the spike." (the control run below)
6. **"Modeling electrodiffusion in this tissue requires efficient numerical methods and robust implementations."** · the KNP-EMI equations (chapter eqs. 1, 5–8)
7. **"Potentials and ion concentrations are computed together, across the neuron, the extracellular space and the glia."** · traces of the axon's membrane potential, the K⁺ next to it, and the astrocyte's potential and K⁺
8. **Tools** and 9. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (the first table below) before the paper.

## Reproduce

```
doors/ch11-dense-cortex/make_video.sh            # mesh, re-run, checks, frames, video; skips steps whose output exists
doors/ch11-dense-cortex/make_video.sh --from 5   # redo the frames and the video only
doors/ch11-dense-cortex/make_mesh.sh config_edge0125.yml envelopsize+18_edgelengthr+0.0125   # mesh only
```

On a workstation: the mesh in about 20 min (the first run downloads the conda
environments and the MICrONS data), the simulation in about 90 min on 10 MPI
ranks, the checks, frames and video in about 10 min.

## Checked against the paper

From the checkpoints (`check_checkpoints.py`):

| | Ours | Chapter |
|---|---|---|
| Action potential peak | 64 mV | ~65 mV |
| Change in the axon's K⁺ and Na⁺ | 3.5 mM | ~4 mM |
| Glial membrane potential | −85.00 → −84.34 mV (peak; `traces.py`) | up to +0.6 mV |
| Astrocyte K⁺ spread at 2.5 ms | 0.001 mM | "as low as 0.002 mM" |
| Where the astrocyte's K⁺ rises most | processes closest to the axon | the same (Fig. 13A) |

- Against physiology: extracellular volume fraction 23.5 % (about 20 % in tissue); the K⁺ mass balance closes; glial depolarisation 0.66 mV vs a 0.81 mV Nernst shift for the local K⁺ rise.
- The neuron's per-spike numbers (half-width 1.4 ms, 3.5 mM shifts) come from the Hodgkin–Huxley membrane model, not from cortex.
- All numbers are read from the checkpoints: the code's point readouts are unreliable on this mesh (two of the chapter's coordinates land in other cells, `locate_points.py`).

**The regenerated mesh** (the chapter's mesh is not deposited):

| | `config.yml` (code default) | `config_edge0125.yml` (chapter text, used) | Chapter |
|---|---|---|---|
| fTetWild ideal edge length | 50 × envelope (900 nm) | 1.25 % of bbox diagonal (~108 nm) | "1–1.5 % of the bounding box length" |
| Tetrahedra | 677,689 | 946,701 | – |
| Vertices (membrane) | 118,949 (114,344) | 165,707 (116,824) | – |
| KNP-EMI unknowns 4(V+Vm) | 933,172 | **1,130,124** | 1,219,172 (Table 3) |
| Edge length min / max | 12.7 / 1771.5 nm | 4.9 / 354.4 nm | 2.3–5.3 / 423–456 nm (L = 10 µm, Table 1) |
| ECS volume fraction | 23.5 % | 23.5 % | 17–25 % (densest meshes) |

- The formula 4(V+Vm) reproduces Table 3 for L = 10 µm, N = 100.
- The chapter's point on the stimulated axon (Fig. 8C) lies 31–38 nm from cell 56, the stimulus tag in the published config, and the glia tags 71, 90, 95, 100 exist.

**The glia are not at rest at t = 0.** With the config's initial values the
neurons are exactly at rest, but the glia carry a net inward K⁺ current of
6.1 mA/m² and depolarise whatever the spike does. A control run with the
stimulus off separates the two (`drift_check.py`, stimulated − control):

| | stimulated | control (drift) | spike's part |
|---|---|---|---|
| glia 71 / 90 / 95 / 100 φ_m rise at 5 ms (mV) | 0.56 / 0.62 / 0.57 / 0.62 | 0.32 each | 0.24 / 0.30 / 0.24 / 0.30 |
| the same at 2.5 ms (mV) | 0.37 / 0.56 / 0.43 / 0.56 | 0.32 each | 0.06 / 0.25 / 0.11 / 0.24 |
| astrocyte (100): mean K⁺ rise at 5 ms (µM) | 1.86 | 0.80 | 1.06 |
| astrocyte membrane K⁺ rise at 2.5 ms (µM): range, mean | 0.36–1.51, 0.67 | 0.05–0.77, 0.40 | 0.06–0.85, 0.27 |
| … nearest 10 % to the axon / farther half | 0.77 / 0.62 | 0.36 / 0.40 | 0.41 / 0.22 |
| … slenderest / stoutest quarter (local thickness) | 0.79 / 0.55 | 0.44 / 0.33 | 0.34 / 0.21 |
| … Spearman ρ with distance to the axon; with thickness | −0.37; −0.60 | −0.01; −0.44 | −0.61; −0.37 |

So "most in slender processes closest to the neuron" holds for the spike's
part, with closeness to the axon the stronger factor; the glia card's 0.36 µM
floor is drift, and the check card's 0.6 mV glial row is about half drift.

**Membrane model vs the chapter's Table 2** (knp-emi-cgx @ f77619d), not
resolved: glial KCC1 is 0.07·RT/F ≈ 0.0018 A/m² in the code, 0.018 A/m² in
Table 2 (the other cotransporters and both pumps match); NKCC1's Cl⁻
stoichiometry differs between glia and neurons; NKCC1 evaluates to zero
(`f_NKCC1` tests `if ufl.conditional(...)`; no effect in this 5 ms run); the
pump forms differ by cell type; the cause of the glial K⁺ imbalance at rest is
not found.

## Code and data

- **Code:** [knp-emi-cgx](https://github.com/hherlyng/knp-emi-cgx) @ f77619d (MIT), in `external/knp-emi-cgx`; mesh pipeline [EMI-Mesh](https://github.com/scientificcomputing/emimesh) @ b81c9155 (MIT), in `external/emimesh`
- **Environment:** FEniCSx/DOLFINx 0.9, multiphenicsx, PyVista; on eX3 an exact replica (`ex3/env-explicit.txt`) that reproduces the first 20 steps to 3.6×10⁻⁸ of each field's range (`ex3/ident_check.py`)
- **Data:** the public IARPA MICrONS Cortical mm³ segmentation (microns-explorer.org) at 32 × 32 × 40 nm, a 5 µm cube centred at (225182, 107314, 22000) as in the chapter, resampled to 20 nm, the 100 largest cells, fTetWild envelope 18 nm
- **Changes to the published code:** none in knp-emi-cgx; the chapter's `5m/100c` config changed only in paths, end time (5 ms, one stimulus), stimulus period and output interval (`knpemi_5m_100c_1AP.template.yaml`). EMI-Mesh (`patches/emimesh-b81c9155-cpu-and-pins.patch`): OpenCL device from `EMIMESH_CL_DEVICE`, so it runs on the CPU via pocl; versions pinned to releases current at the commit date (Python 3.11, wildmeshing 0.4.1, PyVista 0.46.3, pyacvd 0.3.2); optional `--edgelengthr` for fTetWild's ideal edge length
- **Runs:**

| Run | Where | Wall time | Cores | Memory |
|---|---|---|---|---|
| mesh (`make_mesh.sh`) | workstation | ~20 min | CPU OpenCL | |
| one action potential, 5 ms, 200 steps (`run_knpemi.sh 10`) | workstation | 87 min | 10 ranks | 9.9 GB |
| control, stimulus off (`ex3/run.sbatch`) | eX3 | 48 min | 10 ranks | |

- **Video:** `make_video.sh` runs `check_checkpoints.py`, `traces.py`, `clip_potassium_3d.py` (cube reveal, firing block) and `clip_glia.py` (the astrocyte), then composes `video.yml` with `render/compose_door.py`

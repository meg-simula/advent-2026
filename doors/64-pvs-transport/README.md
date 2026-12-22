# Causemann et al., Nat Commun 2026

*In-silico solute transport via perivascular networks in the human
intracranial space.* [doi:10.1038/s41467-026-77174-z](https://doi.org/10.1038/s41467-026-77174-z)

## The video

**Question:** *0.5 mmol of contrast agent is injected into the fluid spaces. When, where, and how does it reach the brain?*

1. **"The brain is surrounded by fluid and supplied by a dense vasculature."** · the model's domains one at a time, each named as it appears: fluid-filled ventricles, brain, vasculature and perivascular networks (the arteries in their perivascular spaces), surrounding fluid spaces (the subarachnoid space's outer boundary)
2. **Question card** · the paper's tracer, named as the paper does (an MRI contrast agent; the later cards say tracer)
3. **"In the first hours, it rises in the surrounding fluid and perivascular spaces."** · the paper's own movie view (`scripts/make_video.py`), baseline (modelA), stopping at 2, 4 and 6 h after the tracer reached the head (the model's time 0): the tracer in the CSF as a volume in gold, the arteries coloured by the periarterial concentration in rose (Fig. 2B, D)
4. **"Over the course of 24 hours, it spreads deeper into the brain tissue."** · the paper's Fig. 2C as a grid: sagittal, coronal and axial slices at 6, 12, 18 and 24 h; the tracer in the fluid in gold, in the brain in orange (per tissue volume, 0–0.2 mmol/l: the model's concentration is the extracellular one, 20 % of the tissue, as the paper's own slice figures scale it) and around the arteries within 2.5 mm of each plane in rose, 0–2 mmol/l; grey context (the paper's T1 image is not in its public repository)
5. **"Within a day, more than half of the tracer has left the head."** · the baseline's share of the dose in each compartment over 0–24 h: the fluid around the brain and the ventricles, around the vessels, the brain, cleared from the head; at 24 h 42 % left, of which 49 / 31 / 8 / 7 / 5 % (Fig. 2E)
6. **"The perivascular space strikes back: a network of cerebral arteries and veins."** · the perivascular networks of three doors as 1D lines, coloured by net flow on one scale (log 0.1–60 µm/s): a bifurcation (the door on 10 Dec, model C12), a six-generation tree (the door on 16 Dec, vasomotion), and the brain's periarterial network with strong vasomotion (Fig. 4), its perivenous network in warm grey; below each, its paper's year and number of branch points (1, 31 and 609: 145 arterial and 464 venous, three of them venous trifurcations; `pvs_hook.py`)
7. **"In the model, strong low-frequency vasomotion speeds up the perivascular transport."** · a model scenario (the paper adds strong ultraslow vasomotion to the cardiac pulse wave); the periarterial network, cardiac pulsations against vasomotion added, 0 to 12 h; MCA2-L first arrival 4:44 → 2:08 h, 2:36 h earlier, as the paper's "up to 2:36 h" (Fig. 5; `pvs_effects.py`)
8. **"…which in turn accelerates and shifts the tracer distribution pattern."** · sagittal and coronal planes, cardiac pulsations against vasomotion added, the fluid in gold and the brain tissue in orange (0–0.2 mmol/l), 0 to 24 h (Fig. 5F–H)
9. **Tools** (with the MRI data credit: Hodneland et al., PLOS Computational Biology 2019, CC BY 4.0) and 10. **Paper**

About 52 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (Figs. 2, 4 and 5; below) before the paper.

## Reproduce

```
# the runs, on eX3, from a copy of this repository, chained:
sbatch ex3/setup.sbatch
sbatch --dependency=afterok:<setup> ex3/flow.sbatch
sbatch --dependency=afterok:<flow> ex3/transport.sbatch
sbatch ex3/extract.sbatch            # compact extracts -> results/extract/
sbatch ex3/extract3d.sbatch          # 3D extracts -> results/extract3/
sbatch ex3/fig67.sbatch              # Figs. 6-7 runs (checks only) -> extract_fig67/

# the video, on the workstation (each heavy step through render/with_lock.sh):
doors/64-pvs-transport/ex3/fetch.sh                  # the extracts and flow fields home (~520 MB)
doors/64-pvs-transport/make_video.sh frames all      # results/frames/<phase>/ (~15 min)
doors/64-pvs-transport/make_video.sh final           # video, thumbnail, slides
```

The runs take about 4 h on eX3 (flow 47 min on 64 CPUs, transport 3 h on 32); the frames about 15 min on a workstation. The video also needs the authors' repository in `external/brain-PVS-SAS-transport` (`c216a95`), the re-runs of the doors on 10 and 16 Dec (`doors/41-reduced-pvs-flow`, model C12; `doors/53-peristalsis-sleep`, `tree_20cycles_fixed` and `net_compare.npz`) and a Python with pyvista 0.43.4 and VTK 9.3.0 (`PY`; `smoke/build_envs.sh` builds one).

## Checked against the paper

Figs. 2 and 4, from the runs' `mean_concentrations.yml` and the 1D PVS flows:

| | Re-run | Paper |
|---|---|---|
| CSF mean peak, baseline | 1.34 mmol/l after 114 min | 1.33 mmol/l after 114 min (Fig. 2D) |
| Tracer left in the head at 24 h | 41.8 % | about 42 % (Fig. 2E) |
| Of it in CSF / tissue / beyond the network / veins / arteries | 49 / 31 / 8 / 7 / 5 % | the same (Fig. 2E) |
| Peak net periarterial flow, cardiac / strong vasomotion | 7.51 / 60.05 µm/s | the same (Fig. 4) |

Fig. 5: first-time arrival (FTA: first saved time above 0.1 mmol/l, segment mean of the periarterial concentration) and the lag between the PVS peak and the peak in the surrounding space, baseline / high PVS flow:

| | Re-run | Paper (Results, Fig. 5A) |
|---|---|---|
| FTA, basilar artery | 0:52 / 0:58 h | 52 / 58 min |
| FTA, left M2 (MCA2-L) | 4:44 / 2:08 h: 2:36 h earlier | "up to 2:36 h earlier in the left M2 segment" |
| Lag, MCA L / R, high flow | 0:38 / 1:06 h | 0:38 h and 1:06 h |
| Lag, MCA2 L / R, high flow | 0:46 / 1:22 h | 0:46 h and 1:22 h |
| Lag, MCA L / R, baseline | 0:02 / 0:26 h | "nearly simultaneously at the left MCA and with a smaller delay at the right MCA" |

- Further out the difference grows: ACA-A3 2:24 h, ACA-A4 3:40 h, pericallosal R/L 3:12 / 4:10 h earlier. Per network vertex, the median is 3.4 h earlier; 81 % of the vertices are reached more than 6 min earlier, 3 % more than 6 min later (near the roots).
- Figs. 6–7 (the three remaining runs as published; not in the video): with wider perivascular spaces and high flow the first arrival in MCA2-L comes 2:00 h later (paper: up to 2:04 h); a 100× more permeable perivascular wall shifts the first arrivals at the basilar, middle and anterior cerebral arteries by at most 18 min (paper: not substantially affected).

Our own checks for the video:

- The extracts' slice values agree with DOLFIN's point evaluation to 2.6e-5 mmol/l.

## Code and data

- **Code:** [github.com/MariusCausemann/brain-PVS-SAS-transport](https://github.com/MariusCausemann/brain-PVS-SAS-transport) @ `c216a95` (MIT; code and data also at [Zenodo 14749162](https://doi.org/10.5281/zenodo.14749162)); its CI test model passes locally
- **Environment:** Snakemake 8.14.0 with its plugins (as the repo's CI); the repo's own conda env (`environment.yml`: legacy FEniCS 2019.2.0.dev, MUMPS, MPICH), built by Snakemake
- **Data:** shipped in the repo: the T1 segmentation (from the open T1 of Hodneland et al., PLoS Comput Biol 2019, doi 10.1371/journal.pcbi.1007073), the volume mesh and the vessel networks; no MRI processing or meshing is re-run (`--config meshing=False`)
- **Changes to the published code:** none; on eX3, MPICH runs with `HYDRA_LAUNCHER=fork` (it would otherwise try `srun` and hang)
- **Models:** `modelA` (baseline: CSF production flow, cardiac and respiratory dispersion, cardiac PVS oscillation) and `modelA-strongVM` (plus strong vasomotion, 0.1 Hz, amplitude 0.1, wavelength 2 cm); 24 h of tracer each (0.5 mmol injected over the first 2 h), dt = 120 s
- **Runs:**

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| setup: envs, mesh refine (1.29 M cells), 1D PVS flows, MPI check | eX3 | 24 min | 8 | |
| flow: three Stokes solves of the SAS flow, two dispersion fields | eX3 | 47 min | 64 | 30–35 GB per process |
| transport: both models side by side (721 saved steps, 79 GB each) | eX3 | 2 h 56 min | 32 | 97 GB per process |
| extract (`ex3/extract.py`, ~100 MB per model) | eX3 | 4 min | 4 | 2.0 GB |
| Figs. 6–7: LargePVS, LargePVSA, modelB2-100 side by side, with extracts | eX3 | 2 h 35 min | 48 | |

- **Video:** on the workstation, `make_video.sh` runs `finale5.py` (model, movie, grid), `pvs_effects.py` (amounts, pvsnet, strongflow) and `pvs_hook.py` (pvshook), one folder of frames per phase, then composes `video.yml` with `render/compose_door.py`; `compartments.py` holds the colour maps, `ex3/extract3d.py` makes the 3D extracts the volume renders read

# Devold et al., PLoS Comput Biol 2026

*Mechanochemical modeling of exercise-induced skeletal muscle hypertrophy.*
[doi:10.1371/journal.pcbi.1014691](https://doi.org/10.1371/journal.pcbi.1014691)

## The video

**Question:** *Three sessions a week for eight weeks. How much does the muscle grow?*

1. **"Exercise makes muscles grow."** · the paper's realistic muscle, the female left biceps femoris long head (Visible Human data via Andreassen et al. 2023), with its fibres and mesh
2. **Question card**
3. **"Three sessions a week, for eight weeks."** · the protocol: a rest week, then the 24 one-hour sessions appearing one by one
4. **"Each session sets off signals that build protein."** · the paper's signalling model on the same protocol over the first weeks (`signal_ode.py`): IGF1 rising with each session, mTOR (which promotes protein synthesis) stepping up, the myofibrils growing
5. **"Tissue grows at right angles to the fibres."** · the fibres with arrows outward in the cross-section's plane, and the growth tensor of Eq. (10), G(t) = √G(t) I + (1 − √G(t)) a₀ ⊗ a₀ (no growth along the fibre direction)
6. **"Over the weeks, the muscle thickens."** · nine weeks of computed growth, ×10 on screen as the paper's Fig. 6A, coloured by the true displacement (up to 1.54 mm), the volume and mid cross-section area rising
7. **"The fibres inside the muscle decide which way it grows."** · the grown muscle turning to its other side; volume +8.8 %, mid cross-section area +4.1 % (the growth factor is one number for the whole muscle, the fibres set the direction)
8. **"As it grows, the muscle slows its own growth."** · mid cross-section area, volume and protein synthesis rate k_M over the weeks (the rate constant, lowered by the CSA feedback of Eq. 11)
9. **Tools** and 10. **Paper**

About 29 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (the realistic muscle, Fig. 6C–D, and the idealized one, Fig. 4C–E; below) before the paper.

## Reproduce

```
# the realistic muscle (Fig. 6), on eX3:
sbatch ex3/setup.sbatch                                   # the authors' image as Apptainer
sbatch -t 00:45:00 --export=ALL,PROTO=testing,FREQ=1 ex3/run.sbatch   # output test
sbatch --export=ALL,PROTO=defreitas,FREQ=10 ex3/run.sbatch            # ~5 h
# copy results/BFLH_VHF_Left_defreitas from the cluster to results/, then:
doors/65-muscle-growth/make_video.sh                   # or: make_video.sh 16x9
# the idealized muscle (Fig. 4, the carousel's checks), on the workstation:
doors/65-muscle-growth/run.sh idealized defreitas      # ~1 h
```

The idealized muscle runs serially in about an hour, the realistic one on one core in about 5 h; the frames and video take a few minutes.

## Checked against the paper

Fig. 4C–E, MWF protocol, idealized muscle:

| Quantity after nine weeks | Re-run | Paper (read off the plots) |
|---|---|---|
| Mid cross-section area | +8.35 % | ≈ +8 % |
| Volume | +8.28 % | ≈ +8 % |
| Protein synthesis rate k_M | 0.00841 /h | ≈ 0.0084 /h |
| Largest growth displacement | 1.05 mm | 0.99 mm (Fig. 4F colour bar) |

Fig. 6, MWF protocol, realistic muscle (female left biceps femoris long head):

| Quantity after nine weeks | Re-run | Paper (Results text, across its 12 muscles) |
|---|---|---|
| Volume | +8.83 % | "approximately 8–9%" (Fig. 6D) |
| Mid cross-section area | +4.13 % | "only 3–6%" (Fig. 6C) |
| Protein synthesis rate k_M | 0.00918 /h | decays from its baseline (Fig. 6B) |
| Growth pattern | uneven: largest displacement 1.54 mm, about 3 cm from the mid cross-section of the 25 cm muscle | "spatially heterogeneous", peak in "specific regions of the muscle belly" (Fig. 6A) |

- The cluster's output test matches the workstation run exactly (`growth_results.csv` and the output times identical).

## Code and data

- **Code:** [github.com/ingvilddevold/muscle-growth](https://github.com/ingvilddevold/muscle-growth) ([Zenodo 17902802](https://doi.org/10.5281/zenodo.17902802)), as shipped in the authors' image under `/repo`
- **Environment:** the authors' image `ghcr.io/ingvilddevold/muscle-growth:v0.1.2` (DOLFINx 0.10, adios4dolfinx); network disabled, memory capped at 6 GB through Docker
- **Data:** the idealized fusiform mesh (`meshes/muscle-idealized`) and the realistic female left biceps femoris long head (`meshes/VHF_Left_Muscle_BicepsFemorisLong_smooth`, Visible Human Dataset as processed by Andreassen et al., Scientific Data 2023, CC BY 4.0), both in the code's repository
- **Changes to the published code:** none; `run.sh` runs the Snakefiles' `runGrowthSimulation` rule (`scripts/run_coupled_growth.py` with `exercise_eq_reduced_k1.yml`, `material_rohrle.yml`)
- **Runs:**

| Run | Where | Wall time | Cores | Memory |
|---|---|---|---|---|
| idealized, `defreitas` (MWF: one rest week, then 1 h sessions on days 1, 3, 5 for 8 weeks; 1512 growth hours) | workstation | 63 min (3771 s) | 1 | ~0.6 GB |
| realistic, `testing` (the code's 27 h protocol): workstation / eX3 output test | workstation / eX3 | 168 s / 344 s run, 7 min 39 s job | 1 | 1.0 GB (eX3) |
| realistic, `defreitas` (Fig. 6A; output every 10 h, as `Snakefile_realistic.smk`; 8,512 cells, 48,137 unknowns) | eX3 | 5 h 7 min (simulation 18,317 s) | 1 | 0.96 GB |

- **Video:** `make_video.sh` runs `extract.sh` (`extract_views.py` in the authors' image: the quadratic mesh, the growth displacement per output time, the fibres at the mesh nodes, the mid cross-section where the code measures the CSA), `signal_ode.py` (the signalling model alone, in the image), `paper_front.py` (the first page without the contact e-mail line) and `muscle_frames.py`, then composes `video.yml` with `render/compose_door.py`

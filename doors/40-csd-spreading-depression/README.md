# Ellingsrud et al., eNeuro 2022

*Validating a computational framework for ionic electrodiffusion with cortical
spreading depression as a case study.*
[doi:10.1523/ENEURO.0408-21.2022](https://doi.org/10.1523/ENEURO.0408-21.2022) · CC BY 4.0

## The video

**Question:** *A spreading depression wave crosses the cortex. How fast, and how much does the extracellular space shrink?*

1. **"A simulated view of the cortex, seen from above and zoomed out."** · a 1.6 mm square of resting tissue, the computed wave entering at a corner (the 1D model's solution drawn as a plane wave along the diagonal)
2. **"Each point in space holds neurons, glial cells and extracellular space."** · a cube in three slices, as wide as the resting volume fractions (50 / 30 / 20 %)
3. **Question card**
4. **"In the model, the wave crosses at about 6 mm per minute."** · extracellular K⁺ from above, model time 0–32 s
5. **"In the model, the extracellular space behind it shrinks by up to 40 %."** · the extracellular volume relative to rest, with a probe at 0.5 mm reading its value (largest at 31 s, −39.7 %, which the slide shows; −39 % at 32 s)
6. **"At one point, as the wave passes."** · traces at the probe, one row at a time: K⁺, Na⁺ and Cl⁻ outside, the neuronal membrane potential, the DC shift, the extracellular space
7. **"The model next to experiments."** · one bar per quantity, the experimental range (the paper's ranges from its Table 3 studies, as its text gives them, e.g. 3.61–4.4 mm/min; measurements since 2016 hatched), the run as a dot
8. **"Still hard to measure in experiments."** · K⁺ and Na⁺ inside neurons and glia, the glial membrane potential (recorded in vivo during spreading depression in cats, Sugaya et al. 1975, and rabbits, Higashida et al. 1971, 1974; none found since 2016), the volume changes and the water entering the cells
9. **Tools** and 10. **Paper**

In experiments in mice the wave moves 3.6–4.4 mm/min (the paper's
comparison) and the extracellular space shrinks by about 70 % (Yao et al.
2015). About 30 s, 4:5.

## The carousel

The video cards, plus three slides between the tools and the paper:

- **"In the model, the wave moves about 6 mm per minute."** · the wave front against time
- **"In the model, the extracellular space shrinks by 40 %."** · the cube to its largest shrinkage
- **"Checked against the paper"** · Table 2, below

## Reproduce

```
doors/40-csd-spreading-depression/run.sh results/modelA 201   # on a workstation (~25 h), or on eX3:
sbatch ex3/setup.sbatch; sbatch ex3/run.sbatch                 # 38 h
doors/40-csd-spreading-depression/make_video.sh                # model time 0-32 s
```

The code is serial: 0–201 s of model time is 64,320 steps on one core.

## Checked against the paper (Table 2, Model A)

The full run, 0–201 s, read with the authors' own Plotter, as the paper
defines the values (`table2.py`): the mean wave speed from its
`save_wavespeed`, the durations from its `duration.txt` (at x = 1.0 mm,
counted in saved seconds), the amplitudes from its `make_amplitude` at
t = 60 s (the published run script does not call it).

| Quantity | Paper | Ours |
|---|---|---|
| mean wave propagation speed | 5.84 mm/min | 5.84 |
| individual speeds v_i | 5.78–5.85 mm/min | 5.77–5.93 (one mesh cell per second is 0.075 mm/min) |
| DC shift | 11.02 mV | 11.02 |
| neuronal swelling | 11.69 % | 11.70 |
| glial swelling | 7.13 % | 7.13 |
| ECS shrinkage | 39.79 % | 39.79 |
| ECS K⁺ elevation | 76.39 mM | 76.39 |
| ECS Glu elevation | 1.38 mM | 1.38 |
| ECS Cl⁻ elevation | 21.12 mM | 21.12 |
| neuronal membrane potential | 63.36 mV | 63.36 |
| glial membrane potential | 55.14 mV | 55.14 |
| wave front at 60 s (text) | 5.25 mm | 5.20 (the Plotter's front, the largest neuronal potential) |

| Duration (s) | Paper | Ours |
|---|---|---|
| DC shift | 32 | 33 |
| neuronal / glial swelling | 109 / 103 | 110 / 103 |
| ECS shrinkage | 135 | 135 |
| ECS K⁺ / Glu / Cl⁻ elevation | 26 / 20 / 84 | 26 / 19 / 84 |
| neuronal / glial membrane potential | 79 / 45 | 78 / 46 |

- The durations agree to within one saved second.
- The code's DC-shift threshold is −0.5 mV (the paper's text gives −0.05 mV).
- Membrane potentials are φ_N − φ_E.

## Code and data

- **Code:** the paper's code link, bitbucket.org/adaje/supplementary-code-validating-a-computational-framework-for @ `b0ea054` (2021-09-24, LGPL-3.0; also the paper's Extended Data 2)
- **Environment:** conda-forge FEniCS 2019.1.0, the version the paper names (package list in `env-explicit.txt`); the README's image `quay.io/fenicsproject/stable` uses the Docker v1 manifest format, which current Docker and Apptainer refuse to pull. On eX3 the same environment, rebuilt by `ex3/setup.sbatch`
- **Data:** none; the model is 1D (mesh N = 8000 on 0–10 mm)
- **Changes to the published code:** none to the model; `door_run.py` runs `run_CSD_simulation.py`'s own setup (dt = 3.125 ms, 0–201 s, results every second) for its problem B, the paper's Model A, then the authors' Plotter; LaTeX is switched off in the plotter
- **Runs** (serial, one core):

| Run | Where | Model time | Wall time | Memory |
|---|---|---|---|---|
| Smoke test | workstation | 0–2 s | 12.4 min | 0.5 GB |
| Output test (bit-identical to the workstation, `compare_runs.py`) | eX3 | 0–2 s | 21 min 20 s | 0.78 GB |
| Model A | eX3 | 0–201 s | 37 h 39 min | 1.25 GB |

- **Video:** `make_video.sh` runs `extract_xdmf.py` (the run's per-field XDMF series, the same values as the Plotter's reader) and `csd3d_frames.py frames4`, then composes `video.yml` with `render/compose_door.py`

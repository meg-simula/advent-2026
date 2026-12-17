# Ellingsrud et al., Front Neuroinform 2020

*Finite element simulation of ionic electrodiffusion in cellular geometries.*
[doi:10.3389/fninf.2020.00011](https://doi.org/10.3389/fninf.2020.00011)

## The video

**Question:** *Eight axons fire around a ninth. What lifts its membrane potential more, the electric field or the potassium?*

1. **"Neurons fire, sending electrical signals along their axons."** · the whole bundle with the first volley travelling (length shortened 80×, 10 ms slowed 360×)
2. **Question card**
3. **"Potentials inside, across the membranes and outside."** · a cut plane sweeps to x = 200 µm and the computed section with its mesh appears
4. **Same headline, joined** · the section during the first volley: inside potential, membrane potential as a line on each membrane, outside potential in the gaps (µV)
5. **"Repeated firing leaves potassium in the extracellular space."** · the section over 50 ms, ECS K⁺ and the membrane potentials
6. **"The ninth axon doesn't fire, but the potassium lifts it 7 mV."** · its membrane potential with the ions (KNP-EMI) and with potentials only (EMI), and the K⁺ beside it
7. **Tools** and 8. **Paper**

About 29 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (the ninth axon's peak and resting potential, the K⁺ beside it, its K⁺ reversal potential; below) before the paper.

## Reproduce

```
doors/30-knp-emi-axons/run.sh run_3D_axonbundle.py 15m               # timing on the workstation
KNP_MEM=9g doors/30-knp-emi-axons/run.sh "/work/door_run.py 1b 50"   # one run locally (~20 h)
sbatch -J xmas-30-1b --export=ALL,RUN=1b ex3/run.sbatch              # or on eX3 (also RUN=2b)
doors/30-knp-emi-axons/make_video.sh
```

The code is serial: one 50 ms KNP-EMI run takes about 20 h, the EMI run about 4 h, one core each.

## Checked against the paper (Figs. 7D and 8)

`bundle_data.py` extracts at x = 200 µm, the paper's Figs. 7–8 position:

| At axon A (the centre), x = 200 µm | Ours | Paper |
|---|---|---|
| membrane potential, KNP-EMI, highest (Fig. 7D) | −58.88 mV at 43.4 ms | ≈ −58.8 mV at ≈ 43 ms (400 dpi, on the ticks) |
| membrane potential, KNP-EMI, at 15 / 35 / 50 ms | −66.0 / −64.7 / −60.9 mV | ≈ −66 / −64.7 / −60.2 mV |
| membrane potential, EMI, between volleys / lowest | −67.9 / −73.1 mV | ≈ −67.9 / −74 mV |
| membrane potential, EMI, brief rise after the first volley | −62.1 mV at 3.1 ms | ≈ −62 mV |
| the eight neighbours' spikes (vs Fig. 7A, axon A's own spikes when it alone is stimulated) | 2.8, 22.9, 42.8 ms, peaking at 35.6 mV | ≈ 3, 23, 43 ms, ≈ 38 mV |
| ECS K⁺ 0.05 µm from A, 15 / 35 / 50 ms (Fig. 8B) | 4.772 / 5.489 / 6.111 mM | ≈ 4.8 / 5.5 / 6.1 mM |
| ECS Na⁺ 0.05 µm from A, 15 / 35 / 50 ms (Fig. 8A) | 99.25 / 98.54 / 97.93 mM | ≈ 99.25 / 98.55 / 97.95 mM |
| ICS K⁺ at A's centre, 50 ms (Fig. 8D) | 123.60 mM | ≈ 123.6 mM |
| K⁺ reversal potential at A's membrane, 0 / 15 / 35 / 50 ms (Fig. 8F) | −88.98 / −84.33 / −80.60 / −77.73 mV | ≈ −89 / −84.3 / −80.7 / −77.6 mV |

- "0.05 µm from A" is the midpoint of the mesh edge between A's membrane and its neighbour's (P1, so the mean of the two vertices); E_K uses the code's T = 300 K.
- The membrane potential is the mean over A's membrane vertices in the slice, which may explain the ~1 mV differences in the dips.

Our own checks for the video:

- ECS K⁺ is nearly uniform across the section (spread at most 0.05 mM during a volley).
- The potentials on card 4 are relative to the mean outside potential on the section at each step: the code fixes their common constant by ∫φ_i = 0 over all nine axons. φ_i − φ_e equals the saved membrane potential to 1e-5 mV.
- The ions add about 7 mV, sustained (−60.9 against −68.0 mV at 50 ms); at the third volley's peak, −58.9 mV, the field adds to it.

## Code and data

- **Code:** [Zenodo 3492075](https://doi.org/10.5281/zenodo.3492075) (`knp_emi_code.zip`, 2019-10-16, the paper's code link); entry point `run_3D_axonbundle.py` (six runs: KNP-EMI, EMI, EMI with low σ, each with axon A or axons B+C stimulated; 50 ms, dt = 0.1 ms)
- **Environment:** the README's image `ceciledc/fenics_mixed_dimensional:20-02-19`, pinned by digest (mixed-dimensional DOLFIN 2018.2.0.dev0, Python 3.5); on eX3 the same image in Apptainer (`ex3/setup.sbatch`)
- **Data:** none; the script generates its mesh (320×14×14 box, 376,320 tetrahedra, 9 axons)
- **Changes to the published code:** none; `door_run.py` runs one of the six experiments by executing the script's own parameter block unchanged, setting the end time, then only that experiment's block. The code's parameters differ from the paper's Table 1 in places (e.g. `sigma_e_low`, C_M, leak conductances, dt); the match above shows that Figs. 7–8 were made with the code's parameters.
- **Runs** (each step: 25 ODE sub-steps and one direct monolithic mixed-dimensional solve):

| Run | Where | Wall time | Cores | Memory |
|---|---|---|---|---|
| Mesh generation | workstation | ~4 min | 1 | <1 GB |
| KNP-EMI, timing run (4 steps) | workstation | 15 min (~150 s per step) | 1 | 6.4 GB peak in setup |
| KNP-EMI / EMI, axons B and C stimulated, 500 steps | eX3 | 20 h 18 min / 3 h 59 min (136 / 24 s per step) | 1 | – / 1.1 GB |

- **Video:** `make_video.sh` runs `bundle_data.py` (sections, membrane rings, potentials, traces) and `bundle_frames.py` (bundle, cut, potentials, section), then composes `video.yml` with `render/compose_door.py`

# Sætra et al., PLoS Comput Biol 2023

*Neural activity induces strongly coupled electro-chemo-mechanical
interactions and fluid flow in astrocyte networks and extracellular space —
a computational study.* [doi:10.1371/journal.pcbi.1010996](https://doi.org/10.1371/journal.pcbi.1010996) · CC BY 4.0

## The video

**Question:** *Neurons fire. Ions move, potentials shift, cells swell, water flows. How are they coupled?*

1. **"Brain tissue between two blood vessels."** · a vessel network of mouse cortex (Goirand et al. 2021), an arteriole and a venule about 300 µm apart
2. **"Neurons, glia and the extracellular space." / "Each point holds all three."** · a 5 µm cube of cortex (IARPA MICrONS), zoomed out to scale
3. **Question card**
4. **"Firing neurons release potassium."** · extracellular K⁺ across the slice
5. **"The astrocytes take it up, and it drifts along their network."** · K⁺ in the astrocytes
6. **"Near the firing neurons, osmosis draws water into the astrocytes. Further away, it flows out."** · the osmolarity difference across the astrocyte membrane
7. **"The astrocytes swell."** · the astrocyte volume
8. **"Water flows away through the astrocytes and back through the extracellular space."** · the water velocity in each space, and the water crossing the membrane
9. **"How fast the water moves."** · the peak speeds at 200 s, with and without osmosis between astrocytes
10. **Tools** and 11. **Paper**

Cards 4–8 show model time 10–40 s (M2). About 38 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (Table 1, below) before the paper.

## Reproduce

```
doors/49-astrocyte-flow/run.sh                       # M1-M3 on a workstation, then extraction
sbatch --array=1-3 ex3/run.sbatch                    # or on a cluster (after ex3/setup.sbatch)
cd doors/49-astrocyte-flow/work && python ../fine_run.py 25                        # M2, 0-25 s, output every ms
python ../extract.py ../results/data/M2_fine/ M2 ../results/M2_fine_10ms.npz 10 0.001
doors/49-astrocyte-flow/make_video.sh frames all     # cards 1 and 2 need door 12's network and door 1's mesh
doors/49-astrocyte-flow/make_video.sh final          # the video and slides
```

Each scenario is a serial 1D run of 1–1.5 h; the fine re-run takes 9 min.

## Checked against the paper

Table 1 (t = 200 s; at x = 150 µm, or the largest value over x):

| Quantity (Table 1) | M1 ours / paper | M2 ours / paper | M3 ours / paper |
|---|---|---|---|
| astrocyte swelling (%) | 12.90 / 12.9 | 3.74 / 3.74 | 4.55 / 4.55 |
| extracellular shrinkage (%) | 25.80 / 25.8 | 7.48 / 7.48 | 9.11 / 9.12 |
| astrocyte hydrostatic pressure (kPa) | 1.021 / 1.02 | −4.639 / −4.64 | −10.27 / −10.3 |
| extracellular hydrostatic pressure (kPa) | −0.0971 / −0.0971 | −5.673 / −5.67 | −11.31 / −11.3 |
| max astrocyte intrinsic velocity (µm/min) | 0.713 / 0.71 | 34.1 / 34 | 31.0 / 31 |
| max extracellular intrinsic velocity (µm/min) | 1.96 / 2.0 | 75.2 / 75 | 68.9 / 69 |
| max superficial velocity, astrocytes (µm/min) | 0.313 / 0.31 | 14.1 / 14 | 12.8 / 13 |
| max superficial velocity, extracellular space (µm/min) | 0.313 / 0.31 | 14.1 / 14 | 12.8 / 13 |

- [K⁺]e at the centre rises by 6.68 mM in M1 (Sect. 2.2: 6.68 mM).
- Without osmosis between astrocytes the velocities drop by a factor of 34–45 (Abstract); ours 35–48 (M2 and M3 against M1).
- Direction (Fig 5A, M2): the astrocyte water flows away from the firing zone, the extracellular water towards it; the osmotic part points away, the hydrostatic part towards it.

Our own checks for the video:

- The fine re-run equals the full run at every whole second.
- K⁺ leaves the zone mainly through the astrocytes (63 vs 4 µmol m⁻² s⁻¹ at x = 116 µm), mostly by electrical drift (35), as the paper says.
- Water crosses into the astrocytes over x ≈ 116–184 µm and out elsewhere.

The model is a 1D column with closed ends, so the water that leaves through
the astrocytes must return through the extracellular space.

## Code and data

- **Code:** the model `ffian`, [github.com/martejulie/fluid-flow-in-astrocyte-networks](https://github.com/martejulie/fluid-flow-in-astrocyte-networks) @ `99bfe16` (MIT), and [github.com/martejulie/fluid-flow-in-astrocyte-networks-analysis](https://github.com/martejulie/fluid-flow-in-astrocyte-networks-analysis) @ `fbc8037` (MIT)
- **Environment:** built from the code's `environment.yml` (DOLFIN 2019.1.0, Python 3.10; full list in `env-explicit.txt`); the README's Docker image is not publicly pullable
- **Data:** the authors' inputs; card 1: Goirand, Le Borgne & Lorthois (Nat Commun 2021), [doi:10.7910/DVN/QJDUUA](https://doi.org/10.7910/DVN/QJDUUA) (CC0); card 2: IARPA MICrONS
- **Scenarios:** water crosses the membranes by osmosis and pressure in all three; between astrocytes it moves by pressure (M1), pressure and osmosis (M2), and M3 adds electro-osmosis in the extracellular space
- **Changes to the published code:** none (`door_run.py` and `fine_run.py` call the authors' model and solver)
- **Runs:**

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| M1 / M2 / M3, 250 s | eX3 | 1 h 30 min / 58 min / 59 min | 1 | 0.28 GB |
| M2, 0–25 s, output every ms | workstation | 9 min | 1 | 0.15 GB |

- **Video:** `make_video.sh` runs the card scripts and composes `video.yml` with `render/compose_door.py`

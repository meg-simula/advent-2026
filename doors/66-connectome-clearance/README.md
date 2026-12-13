# Brennan et al., bioRxiv 2026

*One night of sleep deprivation reduces spatially patterned human brain
clearance: implications for simulated tau propagation.* Preprint, v2,
14 Oct 2026. [doi:10.1101/2025.06.03.657596](https://doi.org/10.1101/2025.06.03.657596)

**Not a reproduction:** the paper used personal data, so this door shows
simulation scenarios with synthetic data informed by the paper, run with the
published simulation code. Model computations only; no sleep, Braak or
disease claims.

## The video

**Question:** *Misfolded proteins are thought to spread along connections like these. Can brain clearance control the spread?*

1. **"A connectome: bundles of nerve fibers that wire brain regions together"** · the braingraph.org group average, 1,058 regions
2. **Question card**
3. **"Clearance varies from region to region."** · clearance on the connectome, uniform at the mean, then the clinical pattern at the same mean
4. **"In the model, clearance decays as the protein arrives."** · the clinical-pattern run over 60 model years, protein above and the computed clearance below
5. **"In simulations, this pattern delays the entorhinal 15 % mark by 3 years."** · entorhinal means: uniform, 200 of the 1,000 shuffles as a grey cloud, then the clinical pattern; the 15 % mark is the paper's activation threshold (stage onset), reached at 9.9 instead of 7.1 model years
6. **"Twice the clearance, 13 years later."** · whole-brain curves at 0.283 and 0.566 λ_crit, the reference 0.40 in grey
7. **Tools**
8. **"The paper used personal data. So this is not a reproduction of the paper, rather simulation scenarios with synthetic data informed by it."** · text card
9. **Paper**

Labels say "relative protein concentration" (the share of a region's
capacity) and "clearance per model year". About 30 s, 4:5.

## The carousel

The video cards, plus **"In simulations, clearance decays first where the spread starts."** after card 4: the decay curves, entorhinal and last regions, uniform against the clinical pattern. There is no check card against the
paper's person-based numbers.

## Reproduce

```
doors/66-connectome-clearance/make_video.sh      # Fig. 3B values, runs, shuffle test, frames, video
```

Everything runs on a workstation, under 1 GB and seconds per clearance level;
`make_video.sh` downloads the connectome on first use.

## Checked against the paper

- `simulation_core.py` implements Eq. (1a,b), the parameters (ρ 0.01, α 2.1, β 1, λ_crit 0.72 yr⁻¹), the seed (1 % of p* in the entorhinal cortex), the calibration (0.40 λ_crit) and the numerics (LSODA, rtol 1e-6, atol 1e-9, 401 points over 100 years, 15 % activation) as stated in the paper.
- With uniform clearance the six stages activate in exact Braak order, as the paper states for homogenised maps.
- The clinical pattern uses the reference cohort's cohort-level k_out per Braak stage, read off Fig. 3B (no table in the text, supplement or code package): the diamonds are taken from the PDF's vector drawing (`mutool trace`), calibrated on the panel's tick marks, which reproduces the two values the text states (I and VI) and stage I's credible interval.

| Braak stage | I | II | III | IV | V | VI |
|---|---|---|---|---|---|---|
| k_out (h⁻¹) | 0.0681 | 0.0629 | 0.0544 | 0.0527 | 0.0459 | 0.0458 |
| source | Fig. 3B; text 0.068 (CrI 0.056–0.082) | Fig. 3B | Fig. 3B | Fig. 3B | Fig. 3B | Fig. 3B; text 0.046 |
| λ0 in the run (λ_crit) | 0.566 | 0.523 | 0.452 | 0.438 | 0.382 | 0.381 |

## Code and data

- **Code:** Clearance_Dynamics v1.0.0, [Zenodo 22683987](https://doi.org/10.5281/zenodo.22683987) (MIT), `simulation_core.py`
- **Environment:** SciPy, NumPy, PyVista, Matplotlib
- **Data:** braingraph.org's openly linked group average of the healthy OASIS-3 connectomes, Lausanne scale 5 (`Healthy_Averaged_graph_Scale5.graphml`, 1058 nodes; cite Kerepesi et al., Cogn Neurodyn 2017), in place of the paper's HCP graph (behind the HCP data-use terms); the paper's published cohort-level Braak-stage averages (Fig. 3B), no individual data
- **Changes to the published code:** none to the model; `door_run.py` wraps the graph parser to normalise the node names (`ctx-lh-` prefix, trailing space; hippocampus and amygdala named from `dn_name`) so the code's seeds and Braak table apply, and adds the file's missing closing tags to a copy
- **Scenarios:**

| In the paper | Here |
|---|---|
| Each subject's fitted clearance map (not public) | the same clearance at every node, λ0 = c · λ_crit (the paper's "homogenised" construction), c at nine levels from 0.20 to 0.566 |
| Calibration on the reference cohort's mean | not needed: levels set directly in units of λ_crit |
| — | the clinical pattern: each node at its Braak stage's rate (the code's own Braak table), scaled to the brain-wide mean 0.40 λ_crit; the 28 nodes in no stage at the node mean |

- **Runs** (workstation; `door_run.py`):

| λ0 / λ_crit | whole-brain mean reaches 15 % | last group of regions reaches 15 % |
|---|---|---|
| 0.283 | 25.4 years | 29.9 years |
| 0.40 (the paper's reference) | 29.7 | 34.9 |
| 0.566 | 38.8 | 45.9 |

| 15 % reached (model years) | uniform 0.40 | Braak pattern | difference |
|---|---|---|---|
| whole-brain mean | 29.7 | 31.5 | +1.8 |
| entorhinal cortex (stage I) | 7.1 | 9.9 | +2.8 |
| stage VI regions (the last stage group) | 34.9 | 35.6 | +0.7 |

- Nine hippocampal-subfield nodes carry no positions and never receive protein, so the whole-brain mean levels off at 0.99.
- **Clearance decay** (`decay_runs.py`, on the 0.25-year output grid): entorhinal clearance halves at 12.2 years (uniform) and 15.2 (clinical pattern), the last regions' (stage VI) at 40.0 and 40.8 years, as the carousel's decay curves label them.
- **Shuffle test** (`braak_permutation.py`, the paper's permutation test, SI S17, 1000 permutations): shuffled patterns advance onset by 2.73 years (79 hemispheric units) and 3.06 (40 bilateral units); the clinical pattern delays onset more than all of them. `braak_shuffle_curves.py` re-runs 200 of the hemispheric shuffles for card 6 (onsets 6.86–9.43 years, against 9.93 for the pattern and 7.10 uniform).
- **Video:** `make_video.sh` runs `fig3b_values.py`, `door_run.py`, the shuffle test, `connectome_frames.py`, `braak_frames.py`, `decay_runs.py` and `decay_frames.py`, then composes `video.yml` with `render/compose_door.py`

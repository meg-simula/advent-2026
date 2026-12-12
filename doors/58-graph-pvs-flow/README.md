# Gjerde et al., J Math Biol 2024

*Directional flow in perivascular networks: mixed finite elements for
reduced-dimensional models on graphs.* [doi:10.1007/s00285-024-02154-0](https://doi.org/10.1007/s00285-024-02154-0)

## The video

**Question:** *A branching artery tree pulses. How does the perivascular network respond?*

1. **"The return of the perivascular network"** · the model's network of lines, an idealized artery tree (as in the door on 10 Dec)
2. **Question card**
3. **"Every heartbeat creates flow in and out"** · the computed flow on every line, two heartbeats slowed 2×, mean speed |q| / A and one cone per vessel for the direction
4. **"But a little more goes in than comes back."** · the net volume through the root, Q(t), over 15 heartbeats
5. **"Wide capillaries let a small net flow through."** · the artery–capillary–vein network rebuilt from the paper's description, the net mean speed per heartbeat
6. **"Ten times narrower, and the net flow vanishes."** · the same network, capillaries 10× narrower
7. **"Though the fluid still moves back and forth."** · capillaries 100× narrower, the peak speed in a heartbeat
8. **"In a cortical vessel network, the flow only goes back and forth."** · the image-based network (Goirand et al. 2021, after Blinder et al. 2013), mean speed on a log scale, one heartbeat slowed 4×; the net flow is below 10⁻⁴ of the volume moved (the paper explains it by the high resistance around the capillaries)
9. **Tools** and 10. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (the summary table below) before the paper.

## Reproduce

```
doors/58-graph-pvs-flow/run.sh fig3_N5_gamma1_ts50 --Ns 5 --gamma 1.0 --time_steps 50
doors/58-graph-pvs-flow/run_flux.sh                          # flux on every branch
doors/58-graph-pvs-flow/run_table3.sh 5 0.8 50 1 0.1 0.01    # Table 3 networks
# cortical network, in the graphnics image (see cortex_run.py):
#   python3 cortex_run.py <Network1_Figure_Data.txt> <steps> <swap 0|1>
doors/58-graph-pvs-flow/make_video.sh                        # frames and video
```

All serial on a workstation: the tree and Table 3 runs take 1–2 min each
(under 0.3 GB), the cortical network about 35 min (1.3 GB).

## Checked against the paper

| Run | Steps | Wall | Peak (anon) | ⟨Q⟩ (η) at the inlet |
|---|---|---|---|---|
| Fig. 3 setup, `--Ns 5 --gamma 1.0` (script default 25 steps/cycle, 25 cycles) | 624 | 74 s (~40 s solve at 16 steps/s) | 0.24 GB | 0.695 µL (3.6 %) |
| same, `--time_steps 50` (50 steps/cycle, 50 cycles) | 2,499 | 70 s | 0.20 GB | **0.804 µL (4.2 %)** |
| **Paper, Table 2** (N_gen = 5, γ = 1, marked *, = Fig. 3) | | | | **0.81 µL (4.0 %)** |

- The paper refined steps/cycles "until the reported numbers were accurate to the first digit"; the 50-step run matches to two digits. Over an exact forcing period the same run gives 0.812 µL (4.3 %).

**Table 3, artery–capillary–vein networks (rebuilt from the paper's description):**

| N_gen | capillaries | net per heartbeat, exact (η) | window method (simulation.py) | paper (Table 3) | wall, peak |
|---|---|---|---|---|---|
| 3 | × 1 | 0.18 µL (0.76 %) | 0.15 µL (0.65 %) | 0.2 µL (0.9 %) | 55 s |
| 3 | × 0.1 | 0.007 µL (0.02 %) | −0.04 µL (−0.11 %) | 0.0 µL (0.0 %) | 49 s |
| 3 | × 0.01 | 0.0002 µL (0.00 %) | −0.04 µL (−0.13 %) | 0.0 µL (0.0 %) | 46 s, 0.16 GB |
| 4 | × 1 | 0.38 µL (1.17 %) | 0.34 µL (1.06 %) | 0.4 µL (1.3 %) | 64 s |
| 4 | × 0.1 | 0.007 µL (0.01 %) | −0.05 µL (−0.11 %) | 0.0 µL (0.0 %) | 63 s |
| 4 | × 0.01 | 0.0002 µL (0.00 %) | −0.06 µL (−0.13 %) | 0.0 µL (0.0 %) | 79 s, 0.17 GB |
| 5 | × 1 | 0.61 µL (1.62 %) | 0.57 µL (1.52 %) | 0.7 µL (1.8 %) | 92–126 s |
| 5 | × 0.1 | 0.004 µL (0.01 %) | −0.07 µL (−0.12 %) | 0.0 µL (0.0 %) | 108 s |
| 5 | × 0.01 | 0.0002 µL (0.00 %) | −0.07 µL (−0.13 %) | 0.0 µL (0.0 %) | 107 s, 0.19 GB |

- The rebuilt network matches Table 3 to its first digit for N_gen = 3 and 4 and is 0.1 µL low for 5 (the capillary length and the venous offset are details the paper does not give).
- Net in at the arterial root equals net out at the venous root to 10⁻⁴ µL.
- The back and forth grows as the net flow vanishes: at N_gen = 5, the volume moved in through the inlet per heartbeat (exact period) is 38.1 µL with capillaries × 1, 54.2 µL with × 0.1 and × 0.01.

**The image-based cortical network (Sect. 3.3, Fig. 4):**

| | `Network1_Figure_Data.txt` | Gjerde et al. 2024, Sect. 3.3 |
|---|---|---|
| extent | 926 × 946 × 1077 µm | 1 mm³ |
| edges | 13,894 (no fictitious) | ~15,000 |
| capillaries | 12,756 | 12,559 |
| arterioles / arteries | 216 | 918 |
| venules / veins | 922 | 216 |

- Loaded into an undirected networkx graph (parallel vessels overwrite each other), the dataset gives exactly the paper's counts, with "arteries" and "veins" swapped in the text.
- The cortical runs use the dataset's labels (and, as a check, the swapped ones); the result holds with either.

**Summary:**

| | Ours | Paper |
|---|---|---|
| Tree (Fig. 3), net flow at the root per heartbeat | 0.812 µL, 4.3 % (exact period); 0.804 µL, 4.2 % (window method) | 0.81 µL, 4.0 % (Table 2) |
| Rebuilt artery–capillary–vein networks, net per heartbeat (N_gen 3 / 4 / 5, × 1) | 0.18 / 0.38 / 0.61 µL | 0.2 / 0.4 / 0.7 µL (Table 3) |
| Narrow capillaries (× 0.1, × 0.01) | ≤ 0.007 µL | 0.0 µL (Table 3) |
| Cortical network, net flow / volume moved | < 10⁻⁴ | none (Fig. 4) |
| Cortical network, venous ends' flux / arterial | 2 % | negligible (Fig. 4) |

## Code and data

- **Code:** [github.com/IngeborgGjerde/mixed-fem-on-graphs](https://github.com/IngeborgGjerde/mixed-fem-on-graphs) @ `21c09ac` (2023-12-22; no licence file), `section_4_perivascular_simulations/simulation.py`
- **Environment:** `ghcr.io/ingeborggjerde/graphnics:v1.0.0` (DOLFIN 2019.2.0.dev0 mixed-dimensional, fenics_ii, Python 3.6) with graphnics @ `c8ec30e` (2023-08-09) on `PYTHONPATH`, as graphnics' own Dockerfile at that commit builds it
- **Data:** the cortical network of Goirand, Le Borgne & Lorthois (Nat Commun 2021), Harvard Dataverse [doi:10.7910/DVN/QJDUUA](https://doi.org/10.7910/DVN/QJDUUA) (CC0), from the Blinder et al. (2013) mouse vibrissa cortex data; not in the published code
- **Changes to the published code:** `patches/simulation-tree-kwarg.patch` (2 lines in `simulation.py`):
    1. drops the `remove_overlapping_edges=False` keyword, which no public graphnics revision has (`False` is the public generator's behaviour)
    2. sets the edge attribute `type = 3` (artery) on every tree edge, which `vasomotion.py` reads and the public generator does not set
- **Not public:** the paper's version of `generate_arterial_tree.py`, so `--connectome 1` cannot run; the Table 3 networks are rebuilt by `table3_run.py` and the cortical network converted by `cortex_run.py`, both with the published model and time stepping unchanged
- **Net volumes:** graphnics' `time_stepping_stokes` advances the forcing time by slightly more than dt per step, so a window of saved steps spans 1 + 1/(n − 2) forcing periods; `cortex_net.py`, `cortex_run.py` and `table3_run.py` integrate over exactly one forcing period
- **Runs:**

| Run | Where | Wall time | Cores | Memory |
|---|---|---|---|---|
| Fig. 3 tree, 50 × 50 steps (`run.sh`; `run_flux.sh` with the flux on every branch) | workstation | 70 s / 83 s | 1 | 0.20 GB / 144 MB |
| Table 3 networks, 9 runs (`run_table3.sh`) | workstation | 46–126 s each | 1 | ≤ 0.19 GB |
| cortical network, 25 × 25 steps (`cortex_run.py`), labels / swapped | workstation | 2022 s / 1954 s | 1 | 1.3 GB |

- **Video:** `make_video.sh` runs `tree_frames.py`, `table3_frames.py` (cards 5–7) and `cortex_frames.py` (card 8), style in `plotstyle.py`, then composes `video.yml` with `render/compose_door.py`

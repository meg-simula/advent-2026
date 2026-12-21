# Berre et al., SIAM J Sci Comput 2024

*Cut finite element discretizations of cell-by-cell EMI electrophysiology
models.* [doi:10.1137/23M1580632](https://doi.org/10.1137/23M1580632)

## The video

**Question:** *Can we simulate a neuron's electrical activity on a mesh that does not conform to its shape?*

1. **"The EMI equations describe the electrical potential inside and outside excitable cells."** · the reconstructed neuron turning, the EMI equations (2.1a–f), the reconstruction credit
2. **Question card**
3. **"The membrane cuts through a structured background mesh."** · the grid and the cut cubes (coarsest grid)
4. **"Slivers of cut squares make the solver fragile …"** · the sliding cell of Fig. 6d (2D, a grid of N² squares) without ghost penalties: slivers in orange, the condition number traced
5. **"… but adding ghost penalties keeps it stable."** · the same with ghost penalties (γ = 0.1) and the penalty term on the ghost faces
6. **"In the simulation, a stimulus at the top starts a Hodgkin–Huxley action potential that runs down to the cell body …"** · the membrane potential on the neuron (middle grid), with v, m, h, n at a probe point
7. **"… inducing an extracellular potential."** · four horizontal slices, ±0.015 mV
8. **Tools** and 9. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (Figs. 6b, 6d and 7i; below) before the paper.

## Reproduce

```
doors/55-cutfem-emi/run.sh sensitivity_ode.jl
doors/55-cutfem-emi/run.sh sensitivity_pde.jl
doors/55-cutfem-emi/run.sh sensitivity_pde_M500.jl       # the paper's M, ~21 min
doors/55-cutfem-emi/run.sh sensitivity_pde_M500_g01.jl   # γ = 0.1, ~7 min
doors/55-cutfem-emi/run.sh EMI_hh_simulate.jl            # neuron, coarsest grid, ~10 min
sbatch ex3/run.sbatch          # on eX3 (after ex3/setup.sbatch): neuron, middle grid
doors/55-cutfem-emi/make_video.sh
```

The sensitivity studies and the coarsest neuron run take minutes each on one thread of a workstation; the middle-grid neuron needs about 10 GB (29 min on eX3).

## Checked against the paper

Fig. 6 (b–d) is vector in the published PDF; `fig6_values.py` reads its curves from the drawing (`mutool trace`, page 17), calibrated on each box's tick marks; the two boxes of a broken axis cross-check each other.

| Quantity | Our run | Fig. (vector reading) |
|---|---|---|
| 6d, no ghost penalties | 1.6·10⁶ … 3.1·10¹⁸ (M = 500) | 1.6·10⁶ (10^6.20, as ours) … > 10¹⁹ (the δ = 0.83 spike runs off the axis, which shows 10⁶ … 10¹⁹); the spikes at δ = 0.25 and 0.40 are about one decade higher than ours (near-singular values) |
| 6d, with ghost penalties, γ = 0.1 | 1.07·10⁴ … 2.15·10⁴ | 1.07·10⁴ … 2.15·10⁴; paper / ours 0.98 … 1.02 at our shifts, median 1.00 |
| 6d, with ghost penalties, γ = 1 (the published loop `for γ in [0,1]`) | 1.1·10³ … 2.2·10³ | about 9× lower than the figure |
| 6b, ODE step, none | 3.4·10¹⁶ … 1.9·10¹⁹ | 4·10¹⁶ … 4.6·10¹⁸ (numerically singular either way) |
| 6b, s₁ʰ | 1.75·10³ … 5.52·10³ | 1.7·10³ … 5.5·10³ |
| 6b, s₂ʰ | 16.3 … 34.3 | 16 … 34 |

- The figure's stabilised level matches γ = 0.1 (the value `EMI_hh_simulate.jl` uses), not the published script's γ = 1; the video uses the γ = 0.1 run.

Fig. 7i, probe peak (raster in the PDF; rendered at 600 dpi and calibrated on its own tick marks, 16.9 px per mV, 1370 px per ms, reading each curve's centre at its peak; the line is 10 px wide, and the green curve is drawn over the orange one, so the orange curve is read from its lower edge):

| Grid | Ours | Fig. 7i |
|---|---|---|
| h = 2.1 (54 × 73 × 18) | 35.3 mV at 1.07 ms | ≈ 34.6 mV at 1.10 ms (blue) |
| h = 1.45 (78 × 106 × 26) | 38.52 mV at 0.94 ms | ≈ 36.3 mV at 0.91 ms (orange) |
| h = 1.05 | — | ≈ 36.6 mV at 0.91 ms (green) |

- The middle grid's peak is about 2 mV higher than read off Fig. 7i (and 0.03 ms later); the coarsest grid's is 0.7 mV higher.

All workstation runs (1 thread; wall times include ~2.5 min of Julia compilation):

| Script | Setting | Wall | Peak | Result | Paper |
|---|---|---|---|---|---|
| `sensitivity_ode.jl` (Fig. 6b), as published | N = 32, M = 100 (99 positions) × {none, s₁ʰ, s₂ʰ} | 166 s | 0.66 GB | none: κ = 3·10¹⁶ … 2·10¹⁹ at **all** positions (numerically singular); s₁ʰ: 1.8·10³ … 5.5·10³; s₂ʰ: 16 … 34 | "very high", singular at δ = 0.315, 0.43; s₁ʰ 10³–10⁴; s₂ʰ 10–10² |
| `sensitivity_pde.jl` (Fig. 6c–d, multi-dimensional), as published | N = 32, **M = 4** (3 positions), γ ∈ {0, 1} | 191 s | 0.82 GB | γ = 0: 1.7·10⁶ … 3.0·10¹²; γ = 1: 1.20·10³ … 1.23·10³ | — |
| `configs/sensitivity_pde_M50.jl` | M = 50 (49 positions) | 303 s | 0.84 GB | γ = 0: 1.6·10⁶ … 1.1·10¹³ (7 positions > 10¹⁰); γ = 1: 1.1·10³ … 2.2·10³ | "practically constant" with stabilisation |
| `configs/sensitivity_pde_M500.jl` (Fig. 6d) | M = 500, γ ∈ {0, 1} | 1252 s | 1.5 GB | γ = 0: κ = 1.58·10⁶ … 3.05·10¹⁸ (85 of 499 shifts > 10¹⁰); γ = 1: 1.12·10³ … 2.18·10³ | Fig. 6d |
| `configs/sensitivity_pde_M50_gx.jl` | M = 50, γ ∈ {0.1, 10} | ~3 min each | 0.9 GB | γ = 0.1: 1.07·10⁴ … 2.13·10⁴; γ = 10: 7.0·10² … 7.3·10² | |
| `configs/sensitivity_pde_M500_g01.jl` | M = 500, γ = 0.1, 499 shifts (δ = 0.002 … 0.998) | 440 s | 1.25 GB | 1.07·10⁴ … 2.15·10⁴ | Fig. 6d |
| `configs/EMI_hh_simulate.jl` (Sect. 6.7, Fig. 7), coarsest grid | 54 × 73 × 18 (h = 2.1), 0–1.5 ms, Δt = 0.01 ms | 610 s | 4.6 GB | probe peak 35.3 mV at 1.07 ms; extracellular potential on four slices −0.013 … 0.009 mV | Fig. 7h–j |

- The singular cases δ = 0.315 and 0.43 are in the ODE study (Fig. 6b); with the published M = 100 (δ in steps of 0.01) those δ are not sampled, and in the re-run the unstabilised mass matrix is numerically singular (κ > 10¹⁶) at every position.
- The single-dimensional variant (Fig. 6c) is not in the published script.

## Code and data

- **Code:** the paper's supplementary material, [Zenodo 8068506](https://doi.org/10.5281/zenodo.8068506) (`berre_sup_cutfemforemi.zip`, 2023-06-22); Julia scripts, run with `include("...")` as the README says
- **Environment:** `Dockerfile`: `julia:1.9.1` with the README's versions (Gridap 0.17.17, GridapEmbedded 0.8.1, STLCutters 0.1.6, CSV 0.10.9, DataFrames 1.5.0); `run.sh`: network off, 12 GB cap (`CUTFEM_MEM`), 1 thread; on eX3 `ex3/run.sbatch`, the same image with a persistent Julia depot (the first job recompiles for about 11 min)
- **Data:** a neuron reconstruction (Jongbloets et al., Nat Commun 2017; [NeuroMorpho.Org NMO 76781](https://neuromorpho.org)), meshed to STL by the authors and included in the code record
- **Changes to the published code:** none; environment only:
    - `Dockerfile` · `build-essential`, so MiniQhull (a GridapEmbedded dependency) can compile its Qhull wrapper; without it every cut geometry stops with "QHULL WRAPPER is not properly loaded"
    - `Dockerfile` · the `file` utility, which FileIO calls to read the STL
    - `run.sh` · `using LinearAlgebra` before `include`, since `sensitivity_pde.jl` and `multiprimal_unfitted.jl` call `cond()` without importing it (in the README's REPL workflow an earlier `include` loads it)
- **Settings** (`configs/`, copies with the changes marked `xmas:`, taking precedence in `run.sh`): `sensitivity_pde_M50.jl`, `sensitivity_pde_M500.jl` (the paper's M = 500), `sensitivity_pde_M500_g01.jl` and `sensitivity_pde_M50_gx.jl` (other γ), `EMI_hh_simulate.jl` (the paper's grids; also writes the gating variables at the probe point (−10.118, 72, 2.583))
- **As published, not changed:** `sensitivity_pde.jl` writes `sensitivitymulti0csv` (no dot) while the plotting script reads `sensitivitymulti0.csv`; its level set moves the circle in x only while its radius grows (Fig. 6a draws a diagonal translation), and the video draws the computed geometry; the figures are Fig. 6–7 in the published version (6.2–6.3 on arXiv)
- **Runs (neuron):** the published call (78 × 106 × 36 over 12 ms) and the middle grid run out of memory in the LU factorisation at a 6 GB cap, so the workstation uses the paper's coarsest refinement (the authors' own commented convergence call)

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| coarsest grid, 54 × 73 × 18 (h = 2.1) | workstation | 10 min | 1 | 4.6 GB |
| middle grid, 78 × 106 × 26 (h = 1.45) | eX3 | 29 min | 1 | 10.4 GB |

- **Video:** `make_video.sh` runs `extract_neuron.py` (membrane, cut cells, slices, probe traces; 16,628 membrane points, 1,248 cut cells on the middle grid) and `cutfem_frames.py` (neuron, mesh, slide, action potential, extracellular potential; `AP_RUN` selects the grid), then composes `video.yml` with `render/compose_door.py`

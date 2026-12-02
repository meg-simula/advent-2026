# Boullé et al., SIAM J Sci Comput 2023

*Optimization of Hopf bifurcation points.* [doi:10.1137/22M1474448](https://doi.org/10.1137/22M1474448)

## The video

**Question:** *Can a new shape make the wake swing at a lower characteristic flow speed?*

1. **"Past a critical point, many systems start to oscillate."** · the paper's four examples at their Hopf points, labelled: FitzHugh–Nagumo time course, Ginzburg–Landau, Rayleigh–Bénard and Navier–Stokes eigenmodes
2. **"Flow past an obstacle creates a wake that swings from side to side above a critical speed (Re = 46 past a circle)."** · vorticity of the circle at its onset (as Fig. 8)
3. **Question card**
4. **"An optimiser reshapes the obstacle, area and centre fixed, solving for the onset at every step."** · the steady flow at the onset on each computed shape, with the mesh; the critical Re per step from 46.2 to 20.0
5. **"Past the new shape, the wake already swings at the target Re = 20."** · the circle at Re 46 and the new shape at Re 20 side by side (as Fig. 8)
6. **Tools** and 7. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the paper"** (onset for the circle, its Strouhal number, and the onset after optimising for Re 20) before the paper.

## Reproduce

```
(cd doors/46-hopf-control && docker build -f Dockerfile.firedrake2023 -t hopf46:firedrake2023 .)
# in that image, from external/HopfControl:
#   (cd FitzHugh_Nagumo && python3 main.py)
#   (cd Navier_Stokes && python3 main.py)                                   # ~1.5 h
#   (cd Navier_Stokes && python3 navier_stokes.py circle 46.228486 <out>)   # with the fig8-args patch
#   (cd Navier_Stokes && python3 navier_stokes.py Re_20 20 <out>)
doors/46-hopf-control/make_video.sh          # or: make_video.sh 16x9
```

All on a workstation on one core: the shape optimisation about 1.5 h, each
Fig. 8 run 40 min, the frames about 5 min.

## Checked against the paper

| | re-run | paper |
|---|---|---|
| FitzHugh–Nagumo: c2, Hopf c1 | 0.025736, 0.0504 | ≈ 0.026, ≈ 0.05 |
| FitzHugh–Nagumo: µ before → after (µ: the angular frequency at the Hopf point, period T = 2π/µ) | 0.02266 → 0.015700 (T = 277 → 400 ms) | ≈ 2.23e-2 → 1.57e-2, T ≈ 277 → 400 ms (2π/0.0223 would be 282 ms) |
| Obstacle: circle, Re_c and eigenvalues | 46.23, ±0.867i | 46.23, ±0.867i |
| Obstacle: after optimising to Re* = 20 | Re_c = 20.0000 (J = 9.4e-15) | 19.9995 |
| Obstacle shape | stretched vertically, sharp tips; area and centre fixed | "deformed in the vertical direction ... ellipsoid shape with sharp edges" |
| Fig. 8 runs: eigenvalues at the Hopf point | circle 1.2e-6 ± 0.867i (Re 46.23); new shape 7.7e-7 ± 0.628i (Re 20) | |
| Fig. 8 runs: wake period, Strouhal number | 7.22 and 10.0 (2π/ω: 7.25 and 10.0); St 0.138 and 0.100 | T ≈ 7.14 and 9.83 (Fig. 8 caption); St ≈ 0.138 (circle) |
| Rayleigh–Bénard | Ra_c = 1.2334e5, J = 1.76e-4 | "stagnating at ... Ra ≈ 1.23 × 10^5", J ≈ 2.56e-4 |

- The wake oscillation holds its amplitude over both Fig. 8 runs (cross-flow velocity at (5, 0): 0.116 → 0.113 and 0.112 → 0.110).

## Code and data

- **Code:** [github.com/NBoulle/Hopf_Control](https://github.com/NBoulle/Hopf_Control) @ `aa9f14c` (2022-01-28; Apache 2.0; code record Zenodo 5911217); examples `FitzHugh_Nagumo/`, `Ginzburg_Landau/`, `Navier_Stokes/`, `Rayleigh_Benard/`, each `python3 main.py`
- **Environment:** `Dockerfile.firedrake2023`: the 2023-08 Firedrake image (the oldest published), ROL from the prebuilt `pyroltrilinos` wheel, fireshape at the README's commit `2891d813`. The paper's 2021 installer (`Dockerfile`, `firedrake-install --doi 10.5281/zenodo.5762538`) no longer works: it needs `python3-requests`, and the Zenodo API links it uses now return HTTP 400/404. A 2026 Firedrake image needs real porting (R-space unknowns in the Moore–Spence solve); a partial port is in `patches/firedrake2026-port-wip.patch`, not used.
- **Data:** none; the obstacle mesh `Mesh/symmetric_mesh.msh` comes with the code
- **Changes to the published code:**
    - FitzHugh–Nagumo and obstacle optimisation: none
    - `navier_stokes.py` takes the shape, Re and output folder as arguments instead of the hard-coded Re = 200 case, numerics unchanged (`patches/hopfcontrol-aa9f14c-fig8-args.patch`)
    - Rayleigh–Bénard: a stand-in for Fluidity's `vtktools` (`shims/vtktools.py`) and the undefined `param` in `compute_guess` set to the paper's 7.35e4 (`patches/hopfcontrol-aa9f14c-rb-guess-param.patch`); its last line still fails (it saves to a folder it never creates), the results are in `results/rb/solution/`
- **Runs** (all on a workstation, one core; the Fig. 8 runs use Crank–Nicolson, dt = 1/48, T = 15, from the steady flow plus 5 % of the Hopf eigenmode):

| Run | Wall time | Result |
|---|---|---|
| `FitzHugh_Nagumo/main.py` | 43 s | ROL converged in 10 iterations (paper: 7) |
| `Navier_Stokes/main.py`, target Re 20 | 86 min | 8 augmented-Lagrangian iterations, 53 Moore–Spence solves |
| `navier_stokes.py circle 46.228486` / `Re_20 20` | 40 min each | 720 steps of 1/48 to T = 15; 3.3 GB |
| `Rayleigh_Benard/main.py` | 4 h | 100 iterations (its limit) |

- **Video:** `make_video.sh` runs `hopf_frames.py` (modes, circle, shape, wake; `gl_mode.py` for the Ginzburg–Landau eigenmode), then composes `video.yml` with `render/compose_door.py`

# Rognes et al., Geosci. Model Dev. 2013

*Automating the solution of PDEs on the sphere and other manifolds in FEniCS
1.2.* [doi:10.5194/gmd-6-2099-2013](https://doi.org/10.5194/gmd-6-2099-2013) · CC BY 3.0

## The video

**Question:** *How to implement these models with the same high-level code as flat domains?*

1. **"Ocean and atmosphere models rely on numerically solving partial differential equations over the sphere"** · the meshed sphere, cut open
2. **"… and other manifolds more generally."** · linear waves on a torus (the paper's Sect. 5.3, re-run), cut open
3. **"How to implement these models with the same high-level code as flat domains?"** · zoom in to the mesh (the question card)
4. **"In the code, the cell is a triangle embedded in 3D space. The rest is geometry-agnostic."** · the paper's UFL code for the weak Laplacian, `Cell("triangle", 3)` marked
5. **"Under the hood: integrals over each cell T are computed on a reference cell T₀ by a change of coordinates."** · the map from T₀ to T, the Jacobian and its pseudo-determinant (Eqs. 10–12)
6. **"The shallow water equations on the sphere: a test bed for weather prediction and ocean models."** · Williamson test case 5 begins: change in surface height since day 0, with the mountain's contours
7. **"Williamson test case 5, from the standard test set: a layer of fluid flows over a mountain on a rotating sphere."** · the same run continues to day 15
8. **Tools** ("Legacy code: use FEniCSx instead now.") and 9. **Paper**

About 29 s, 4:5; 16:9 too.

## The carousel

The video cards, plus **"Our own check"** (mass over 15 days, below) before the paper.

## Reproduce

```
doors/09-sphere/make_video.sh                    # meshes, Williamson 5 run, frames, video; skips steps whose output exists
W5_SCRIPT=torus_lsw.py doors/09-sphere/run.sh    # the torus run (results/torus_RT1.xdmf), used by the frames
doors/09-sphere/make_video.sh 16x9               # the 16:9 version
```

On a workstation, in the legacy FEniCS container (`quay.io/fenicsproject/dev`,
network off, 4 GB cap): Williamson 5 in about 86 min on one core, the torus in
21 s, the frames in about 3 min.

## Checked against the paper

| | Ours | Paper |
|---|---|---|
| Williamson 5, BDFM2/DG1 on ico5: mass over 15 days (largest relative change) | 5·10⁻¹⁵ | not reported (our own check) |
| Torus, RT1/DG0: total energy over 200 steps (relative change) | 5·10⁻¹⁴ | "energy conservation is observed to machine precision" |

- The paper reports no mass check for Williamson 5 (Sect. 5.5); its statements of conservation to machine precision are for the total energy of the linear shallow water equations on the sphere (Sect. 5.2) and the torus (Sect. 5.3), and for the mass in the transport example (Sect. 5.4, Fig. 12).
- The free surface stays within 4991–5988 m over the 15 days, and day 15 matches the supplement's picture qualitatively (a low north-east of the mountain, a wave train).
- The paper writes the torus with f = 0; the supplement's code defines f = z but does not use it, so the two agree.
- The mountain's contours on the cards are drawn from the test's formula, b = 2000 m (1 − r/R) with r in longitude–latitude.

## Code and data

- **Code:** the paper's supplement ([GMD supplement](https://doi.org/10.5194/gmd-6-2099-2013), in `external/gmd2013-sphere`): `examples/williamson5/w5.py` and `examples/torus/`
- **Environment:** legacy FEniCS 2019 (DOLFIN 2019.2.0.dev0) in the `quay.io/fenicsproject/dev` container; frames with PyVista and meshio
- **Data:** the supplement's icosahedral Earth meshes, `sphere_ico3…6_earth.xml.gz` (`get_meshes.sh`); the video uses ico5
- **Changes to the published code:** ported from FEniCS 1.2 to FEniCS 2019, API changes only; discretisation, time stepping, meshes and parameters unchanged:
    - `w5.py` · Python 3; Expressions with an explicit degree; UFL `CellNormal` instead of the C++ normal Expression; `MixedElement` and an element sum for the enriched BDFM space; LUSolver reuse parameters dropped; one case per run and XDMF output
    - `torus_lsw.py` · the same kinds of change; `TorusMesh` with the current `MeshEditor.open`; the polar-coordinates Expression as a `UserExpression`; XDMF output
- **Runs** (workstation, legacy FEniCS container):

| Run | Wall time | Cores | Memory |
|---|---|---|---|
| Williamson 5, BDFM2/DG1 (the paper's Fig. 15 spaces), ico5, Δt = 180 s, 15 days = 7,200 steps, hourly output | 86 min | 1 | <1 GB |
| Torus, RT1/DG0, TorusMesh(100, 50), Δt = 0.05 to T = 10 | 21 s | 1 | |
| Williamson 5, BDM1 on ico3, ico4, ico5 (port tests) | 12 min (ico4), 82 min (ico5) | 1 | |

- **Video:** `make_video.sh` runs `get_meshes.sh`, `run.sh --family BDFM --order 2 --mesh 5 --days 15 --output-hours 1` and `clip_sphere.py` (sphere, torus, zoom, map and flow frames), then composes `video.yml` with `render/compose_door.py`

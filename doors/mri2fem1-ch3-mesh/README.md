# Mardal et al., Mathematical Modeling of the Human Brain 2022

*Mathematical Modeling of the Human Brain: From Magnetic Resonance Images to
Finite Element Simulation.* Springer 2022,
[doi:10.1007/978-3-030-95136-8](https://doi.org/10.1007/978-3-030-95136-8)

## The video

**Question:** *How do we get from a brain scan to a brain simulation?*

1. **"An MRI scan of the brain."** · three axial T1 slices at their true positions, seen at a slant, cropped to the brain (MRI2FEM dataset)
2. **Question card**
3. **"Take the brain surface"** · the pial surface drawn on the slices, then in 3D
4. **"Fill the volume with 1.1M tetrahedra"** · the fine volume mesh, a notch growing into it
5. **"Simulating diffusion alone"** · the equations
6. *(no headline)* · the computed tracer concentration on the notched hemisphere over the first 24 h, with the hemisphere average; the colour bar's 1 is the surface level, reached at 6 h (the chapter's script raises the boundary value linearly over the first 6 h)
7. **"Simulations like this can be compared with contrast-enhanced MRI."** · coronal, axial and sagittal sections at 3, 6, 24 and 48 h, the computed tracer over the T1, drawn as MRI enhancement is shown
8. **Tools** and 9. **Paper**

About 30 s, 4:5.

## The carousel

The video cards, plus **"Checked against the book"** before the paper.

## Reproduce

```
doors/mri2fem1-ch3-mesh/run.sh            # the chapter's steps at resolution 16, ~6 min
doors/mri2fem1-ch3-mesh/run_fine.sh       # the same at resolution 64, ~30 min
doors/mri2fem1-ch3-mesh/make_video.sh     # frames and video
```

All on a workstation, each step under a 12 GB memory cap. `run.sh [steps]`
runs copies of the chapter scripts in `work/` (steps: stl mesh remesh smooth
repair mesh2 xdmf diffusion; all by default); `run_fine.sh` writes to
`work_fine/`.

## Checked against the book

`results/amounts.png` matches the book's Fig. 3.6.

| | Ours | Book / authors' files |
|---|---|---|
| Total tracer, resolution 16: 6 h / 72 h | 666.5 / 1269.8 AU | ~650 / ~1270 AU (Fig. 3.6) |
| Total tracer, resolution 64: 6 h / 72 h | 380.6 / 1,211.6 AU | – |
| `ernie.mesh` tetrahedra / vertices | 79,056 / 21,416 | 76,025 / 21,556 |
| Point value u(p) at 72 h; at its dip | 0.00137; −2.2e-4 | ~0.0005; ~−1e-4 |
| STL from `lh.pial` | 148,895 vertices, 297,786 triangles | identical |

- The mesh differs slightly because CGAL meshing is not identical across versions; the point value differs as expected for one point of a different mesh (the book: p "has no particular significance").
- The finer mesh takes in less tracer early on: it resolves the thin layer the tracer first enters.

## Code and data

- **Code:** the book's repository, [github.com/kent-and/mri2fem](https://github.com/kent-and/mri2fem) @ `3a8facb` (2023-03-04, latest), scripts in `mri2fem/mri2fem/chp3/` (`all.sh` gives the chapter's order of steps)
- **Environment:** conda-forge FEniCS 2019.1.0, SVMTK 1.3.0, meshio 5.3.5, nibabel 5.5, from the `environment.yml` of [github.com/jorgenriseth/mri2fem-multicompartment](https://github.com/jorgenriseth/mri2fem-multicompartment) v2.1; the book's repository has no environment file
- **Data:** the chapter folder ships the FreeSurfer surface `lh.pial` from the book's MRI2FEM dataset ([Zenodo 4899120](https://doi.org/10.5281/zenodo.4899120), CC BY 4.0); for the video only `orig.mgz`, `brainmask.mgz` and `surf/lh.pial` are unpacked from it; the T1 is cropped to the brain and a 4 mm margin, so no face appears. FreeSurfer's recon-all is not re-run.
- **Changes to the published code** (no science changed):
    1. `mris_convert` needs a FreeSurfer licence; `fs_surface_to_stl.py` (nibabel → meshio) writes an STL identical to the authors'
    2. `meshio-convert` no longer works with current meshio; the chapter folder's own `SVMTk-tet-mesh-to-FEniCS-XDMF.py` is used, as the repository notes
    3. the first `surface_to_mesh.py` run needs `lh.pial.smooth.stl` before the smoothing step, so the authors' committed file is used there; the second run uses ours
- **Runs** (workstation):

| Run | Wall time | Peak memory |
|---|---|---|
| `stl`, `remesh`, `smooth` (Taubin, 10), `repair`, `xdmf` | ~30 s together | <0.4 GB |
| `mesh` (resolutions 16 and 64), `mesh2` (from the smoothed surface) | 125 s + 120 s | 0.9 GB |
| `diffusion` (72 h, τ = 3 min, 1,440 steps, D = 7.2e-3 mm²/min, GMRES + AMG), 79,056 cells | 79 s | 1.1 GB |
| `run_fine.sh`: resolution 64, 1,107,066 tetrahedra; meshing, then diffusion | 68 s + 26 min | 5.1 GB |

- **Video:** `make_video.sh` runs `extract_image.py` (the cropped T1 and brain mask) and `mri2fem_frames.py` (the fine run sampled on three T1 sections, then the frames), then composes `video.yml` with `render/compose_door.py`

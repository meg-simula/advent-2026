# Rendering the doors on eX3

Since 18 Nov 2026 the door videos are rendered on eX3, not the workstation.
The template (`render/compose_door.py`) and the doors' frame scripts run
unchanged in `~/conda-envs/xmas-render` there:

- the workstation's render versions: Python 3.10.22, pyvista 0.43.4, VTK
  9.3.0 (conda-forge's OSMesa build, so the nodes render without a display),
  matplotlib 3.10.9, numpy 1.26.4, scipy 1.15.2, meshio 5.3.5, seaborn 0.13.2,
  h5py, PyYAML, ffmpeg with libx264;
- poppler (`pdftoppm`, the paper card);
- a minimal TeX Live in `~/xmas/texlive` (scheme-basic, plus arev, bera,
  mathdesign, charter, type1cm, cm-super, underscore, geometry, dvipng) for
  the `eq_tex` cards, put on PATH by the env's activation script;
- the house fonts (DejaVu) from the nodes' `/usr/share/fonts`.

| File | What |
|---|---|
| `build_env.sbatch` | creates the env (defq, 4 cores, ~3 min) and runs the check |
| `add_tex.sbatch` | adds poppler and TeX Live, runs the check again (~1 min once installed) |
| `render_check.py` | a headless render, the fonts, libx264, `pdftoppm`, a LaTeX label in arev |

Submit from `~/xmas/render` (with `compose_door.py` and `render_check.py`
copied there). The doors' own render jobs activate the env
(`module load miniforge3/x86_64/24.9.2-0`, `conda activate
~/conda-envs/xmas-render`) and copy only the finished video, thumbnail and
slides home.

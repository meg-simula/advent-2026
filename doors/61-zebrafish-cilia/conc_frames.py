"""The computed Dendra2 concentration spreading from the release site
(ROI 1, dorsal middle ventricle) over the 1900 heartbeats of the transport
runs (856 s), all cilia vs without the dorsal cilia, from extract_conc.py's
vertex values (results/conc_<scenario>.npz: every 10th heartbeat; linear in
time between them, zero at t = 0).

Views to compare (all inside the translucent ventricle shell, one colour scale,
concentration relative to the release site, 0-1):
  slice   the paper's Fig. 2 slice (xz-plane at y = 0.140 mm), seen at an angle
  cloud   the region above 0.25 (the paper's threshold) as a solid, and the
          region above 0.10 (fainter), coloured by concentration
  volume  the field itself, as a glow whose opacity rises with concentration
  both    the slice with the 0.25 surface as a faint outline

Usage: python conc_frames.py preview <view> <out.png>
       python conc_frames.py frames <view> <frames dir> [n frames]
       (appended to the door's frames there, after flow_frames.py's)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flow_frames import FONT, add_shell, plotter, project, shell, side_camera

CASES = [("all_cilia", "all cilia", None), ("rm_dorsal", "no dorsal cilia", "dorsal")]
Y_SLICE = 0.140  # mm, the paper's Fig. 2 plane
CMAP, CLIM = "viridis", (0.0, 1.0)
TURN, LIFT = -28.0, 22.0  # degrees: a raised three-quarter view, so depth shows
# label anchors (mm): the ROI centres (results/roi_centres_mm.json, from the
# repo's ROI tags), moved off the shell so the labels do not cover the field
ROI = {
    int(k): v
    for k, v in json.loads((HERE / "results/roi_centres_mm.json").read_text()).items()
}
LABELS = {
    "release site": (ROI[1], (0.0, 0.0, 0.075)),
    "anterior": (ROI[5], (-0.02, 0.0, -0.11)),
    "middle": (ROI[4], (0.0, 0.0, 0.12)),
    "posterior": (ROI[6], (0.12, 0.0, -0.05)),
}


class Run:
    def __init__(self, scenario):
        r = np.load(HERE / f"results/conc_{scenario}.npz")
        tets = r["tets"].astype(np.int64)
        self.grid = pv.UnstructuredGrid(
            {pv.CellType.TETRA: tets}, r["points"].astype(float)
        )
        self.t = np.r_[0.0, r["t"]]
        self.c = np.vstack([np.zeros(r["c"].shape[1], np.float32), r["c"]])

    def at(self, t):
        k = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
        w = np.clip((t - self.t[k]) / (self.t[k + 1] - self.t[k]), 0, 1)
        self.grid.point_data["c"] = (1 - w) * self.c[k] + w * self.c[k + 1]
        return self.grid


def add_field(pl, grid, view):
    common = {"scalars": "c", "cmap": CMAP, "clim": CLIM, "show_scalar_bar": False}
    if view in ("slice", "both"):
        sl = grid.slice(normal="y", origin=(0.0, Y_SLICE, 0.0))
        pl.add_mesh(sl, name="slice", **common)
    if view in ("cloud", "both"):  # the region above each level, as a solid
        levels = [0.25] if view == "both" else [0.10, 0.25]
        for lev in levels:
            reg = grid.threshold(lev, scalars="c")
            if reg.n_cells == 0:
                pl.remove_actor(f"iso{lev}")
                continue
            surf = reg.extract_surface().smooth(n_iter=30)
            op = 0.22 if (view == "both" or lev < 0.2) else 0.8
            pl.add_mesh(
                surf, name=f"iso{lev}", opacity=op, smooth_shading=True, **common
            )
    if view == "volume":
        b = grid.bounds
        img = pv.ImageData(
            dimensions=(240, 130, 110),
            spacing=((b[1] - b[0]) / 239, (b[3] - b[2]) / 129, (b[5] - b[4]) / 109),
            origin=(b[0], b[2], b[4]),
        )
        vol = img.sample(grid)
        c = np.where(vol.point_data["vtkValidPointMask"] > 0, vol.point_data["c"], 0.0)
        vol.point_data["c"] = c
        pl.add_volume(
            vol,
            scalars="c",
            cmap=CMAP,
            clim=CLIM,
            opacity=[0.0, 0.05, 0.2, 0.45, 0.7, 0.9],
            opacity_unit_distance=0.02,  # mm: opacity per 20 um of depth
            show_scalar_bar=False,
            name="vol",
        )


def panels(view, size=(1080, 540)):
    surf = shell()
    out = []
    for sc, label, missing in CASES:
        pl = plotter(size)
        add_shell(pl, surf, missing=missing, wall=0.08, cilia=0.35)
        side_camera(pl, surf, angle=11.5, turn=TURN, lift=LIFT)
        out.append((Run(sc), label, pl))
    return surf, out


def frame(runs, view, t, size=(1080, 540), labels=False):
    f = ImageFont.truetype(FONT, 32)
    img = Image.new("RGB", (size[0], 2 * size[1]))
    lab = []
    for k, (run, label, pl) in enumerate(runs):
        add_field(pl, run.at(t), view)
        pl.render()
        img.paste(
            Image.fromarray(pl.screenshot(None, return_img=True)), (0, size[1] * k)
        )
        d = ImageDraw.Draw(img)
        d.text(
            (size[0] - 40 - f.getlength(label), size[1] * k + 26),
            label,
            font=f,
            fill=(235, 235, 235),
        )
        if labels and k == 0:
            for name, (xyz, off) in LABELS.items():
                if name == "release site":
                    a = float(np.clip(1.5 - t / 120, 0, 1))  # fades out after ~1 min
                else:
                    a = float(np.clip((t - 60) / 90, 0, 1))  # fades in
                if a > 0:
                    lab.append(
                        {
                            "text": name,
                            "xy": project(pl, np.add(xyz, off), size),
                            "size": 30,
                            "alpha": round(a, 3),
                        }
                    )
    return img, lab


def preview(view, png, times=(45, 180, 450, 856)):
    _, runs = panels(view)
    tiles = [frame(runs, view, t)[0].resize((540, 540)) for t in times]
    sheet = Image.new("RGB", (540 * len(times), 600))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 26)
    for i, (tile, t) in enumerate(zip(tiles, times)):
        sheet.paste(tile, (540 * i, 60))
        d.text(
            (540 * i + 20, 16), f"{view}: t = {t:.0f} s", font=f, fill=(230, 230, 230)
        )
    sheet.save(png)
    for _, _, pl in runs:
        pl.close()


def frames(view, out, n=180, first=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _, runs = panels(view)
    t_end = runs[0][0].t[-1]
    info = []
    for j in range(n):
        t = t_end * j / (n - 1)
        img, lab = frame(runs, view, t, labels=True)
        img.save(out / f"f{first + j:04d}.png")
        minutes = t / 60
        info.append(
            {
                "phase": "conc",
                "t_ms": round(1000 * t, 1),
                "stamp": f"{minutes:.1f} min",
                "labels": lab,
            }
        )
        print(f"\r  conc {j + 1}/{n}", end="", flush=True)
    print()
    for _, _, pl in runs:
        pl.close()
    return info


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        preview(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "frames":  # appended to the door's frames (phase conc)
        out = Path(sys.argv[3])
        meta = out / "frames.json"
        kept = []
        if meta.exists():
            kept = [
                f
                for f in json.loads(meta.read_text())["frames"]
                if f["phase"] != "conc"
            ]
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 180
        info = frames(sys.argv[2], out, n, len(kept))
        meta.write_text(json.dumps({"fps": 30, "frames": kept + info}))

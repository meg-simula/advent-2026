"""Daversin-Catty et al., ACM Trans Math Softw 2021: one frames directory for
compose_door.py, merged from the frame scripts' outputs (see SOURCES; the
output directory's name picks the set).
Usage: python merge_frames.py results/frames3 | results/frames4"""

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("f*.png"):
    f.unlink()
info, k = [], 0
SOURCES = {
    # the use cases from other doors, then the assembly phases
    "frames3": (
        (HERE / "results/uses_frames", "u*.png", "uses.json"),
        (HERE / "results/frames2", "f*.png", "frames.json"),
    ),
    # the codimension-1 opening (md_codim_frames.py), the computed
    # Poisson example (md_frames.py: meshes, poisson, stokes), the assembly
    # phases (md_assembly_frames.py), the closing clips (md_builton_frames.py)
    "frames4": (
        (HERE / "results/codim_frames", "c*.png", "codim.json"),
        (HERE / "results/frames", "f*.png", "frames.json"),
        (HERE / "results/frames2", "f*.png", "frames.json"),
        (HERE / "results/built_on", "b*.png", "built_on.json"),
    ),
}
for src, pat, meta in SOURCES[out.name]:
    frames = json.loads((src / meta).read_text())["frames"]
    files = sorted(src.glob(pat))
    assert len(files) == len(frames), (src, len(files), len(frames))
    for f, i in zip(files, frames):
        shutil.copy(f, out / f"f{k:04d}.png")
        info.append(i)
        k += 1
(out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
print(f"merged {k} frames into {out}")

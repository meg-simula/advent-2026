"""Gather the card frames rendered by the card scripts into one
folder per phase for render/compose_door.py (results/frames_d2/<phase>/,
f0000.png ... and frames.json), as links, so video.yml can compose them.

  card1   card1_vessels.py   the real vessels, then the model's square
  domain  card_domain.py     the computational domain as a cube, the firing strip
  card2   card2_cube.py      door 1's cube, zoomed out to scale
  gap1    card_gap.py        astrocytes joined by gap junctions (illustration)
  gap3    card_gap.py        the two variants (illustration)
  chain   card_chain2.py     the coupled fields at the firing zone
  flowM2  card_chain2.py     the flow at 200 s, with osmosis between astrocytes
  flowM1  card_chain2.py     the same without it
  forces  strip_frames.py    a forces card (the paper's Fig 5A)
  cubes   view_cube.py       the two cubes at 200 s (C4)
  numbers card_numbers.py    peak water speeds, with and without osmosis between astrocytes

The video uses card1, card2, chain and numbers.

Usage: python assemble_d2.py
"""

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPT = HERE / "results" / "options_d2"
OUT = HERE / "results" / "frames_d2"


def frames_of(phase):
    if phase == "card1":
        return sorted((OPT / "card1" / "frames").glob("*.png"))
    if phase == "card2":
        return sorted((OPT / "card2" / "frames").glob("f*.png"))
    if phase == "numbers":
        return sorted((OPT / "numbers").glob("f*.png"))
    if phase == "domain":
        return sorted((OPT / "domain").glob("f*.png"))
    if phase == "chain":
        return sorted((OPT / "chain2" / "chain3_frames").glob("f*.png"))
    if phase == "forces":
        if not (HERE / "results" / "frames" / "frames.json").exists():
            return []
        meta = json.loads((HERE / "results" / "frames" / "frames.json").read_text())
        return [
            HERE / "results" / "frames" / f"f{i:04d}.png"
            for i, f in enumerate(meta["frames"])
            if f["phase"] == "forces"
        ]
    still = {
        "gap1": OPT / "gap" / "G1_network.png",
        "gap3": OPT / "gap" / "G3_variants.png",
        "flowM2": OPT / "chain2" / "flow_M2_200s.png",
        "flowM1": OPT / "chain2" / "flow_M1_200s.png",
        "cubes": OPT / "C" / "C4.png",
    }[phase]
    return [still] if still.exists() else []


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    phases = ["card1", "domain", "card2", "gap1", "gap3", "chain"]
    phases += ["flowM2", "flowM1", "forces", "cubes", "numbers"]
    for k, phase in enumerate(phases):
        files = frames_of(phase)
        if not files:
            print(f"[assemble] {phase}: no frames yet")
            continue
        d = OUT / f"{k:02d}-{phase}"
        d.mkdir(parents=True)
        for i, f in enumerate(files):
            (d / f"f{i:04d}.png").symlink_to(f.resolve())
        meta = {"fps": 30, "frames": [{"phase": phase} for _ in files]}
        (d / "frames.json").write_text(json.dumps(meta))
        print(f"[assemble] {phase}: {len(files)} frames ({len(files) / 30:.1f} s)")


if __name__ == "__main__":
    main()

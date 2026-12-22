"""One card's carousel slide, drawn as render/compose_door.py draws it, without
the other slides: for checking a card while iterating.

Usage: python card_slide.py <video.yml> <card: position or phase> <out.png> [4x5]
(several cards at once: comma-separated; the files get -<position> suffixes)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "render"))
from compose_door import Door


def main(spec, which, out, fmt="4x5"):
    door = Door(spec, fmt)
    ks = door.pick_cards(which)
    out = Path(out)
    for k in ks:
        card = door.cards[k]
        t = card.get("slide_at", 1.0) * card["dur"] * 0.999
        path = out if len(ks) == 1 else out.with_name(f"{out.stem}-{k + 1}{out.suffix}")
        getattr(door, card["type"])(card, t).save(path)
        print("wrote", path)


if __name__ == "__main__":
    main(*sys.argv[1:5])

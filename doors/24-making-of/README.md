# The making-of

How the calendar was made, from the doors' own videos and drawn cards.

## The video

**Statement:** *24 papers. Every result re-run from openly published code.*

1. **I · Every door** · one moment from each door: four one at a time (4, 6, 1 and 21 December), then four, nine and the whole calendar at once
2. **II · The design** · "It started with the full publication list, screened for open code and data."; "One paper a day, each re-run from its published code."; "One question per door, about 30 seconds, one statement per card." (a carousel shown)
3. **III · How each video was made** · "The published code, run again." (the largest runs); "The results checked against the paper."; "Frames drawn from the computed fields."; "Cards composed, then reviewed in drafts."
4. **IV · Curiosities** · the oldest code (2013); time on screen, slowed down 1,120× and sped up about 270 million×; slower than a snail; the longest run (37 h 39 min on one core); the most drafts for one door; no grand adjectives; a tartan background, twice; out of credits
5. **V · In numbers** · the text and code Claude Code wrote, the computing hours and the energy they correspond to, and the messages from a human
6. **A closing line** from *The Tempest*: "What's past is prologue."
7. **Merry Christmas**

About 77 s, 4:5.

## The carousel

The cards as slides, with the highlights as one grid of all 24 doors.

## Reproduce

```
python doors/24-making-of/stats_24.py    # the numbers (results/stats.json)
python doors/24-making-of/make_24.py     # the video, the thumbnail and the slides
```

`make_24.py` trims each door's video (the picture panel only; nothing is
re-rendered) and draws the cards with PIL. It expects the doors' videos and
posters by door id under `overview/video/` and `overview/img/`; the published
copies are the site's `media/DD.mp4` and `media/DD.jpg`.

`stats_24.py` counts, as of the day it runs:

- **Claude Code:** output and input tokens from the project's Claude Code session logs, each response counted once; the novels at about 1.3 tokens per word and 100,000 words per novel
- **Human effort:** the human's typed messages in the main sessions and the days they fall on (counts only)
- **Code:** lines in the tracked `.py`, `.sh`, `.jl`, `.yml`, `.yaml` and `.lean` files under `doors/`, `render/`, `overview/` and `tests/`
- **eX3:** core-hours from Slurm accounting for the calendar's jobs (two hardware threads per core)
- **Workstation:** simulation core-hours and rendering hours, estimated from the project's records
- **Energy, about:** from those hours, at the CPUs' power per core plus 30–60 % for memory, board and fans, times the data centre's overhead (PUE 1.3–1.5) on eX3; the workstation at 4–8 W per busy core and 25–45 W while rendering. Claude's own inference energy is not public and is left out.

The session logs and the eX3 accounting are not published, so the numbers
can be recomputed only where they are available; `--no-ex3` falls back to
the project's own compute record.

## Code and data

- **Code:** `make_24.py`, `stats_24.py`
- **Environment:** Python with Pillow, PyYAML and FFmpeg; DejaVu fonts
- **Data:** the doors' videos and slides; no new simulations

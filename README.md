# The 2026 Rognes Advent Calendar

24 papers. Run each again.

An advent calendar, 1–24 December 2026: <https://marierognes.org/advent-2026/>

Each door is a paper by Marie E. Rognes and her team. Its openly published
code was run again, the numbers were checked against the paper, and a
short video shows what the simulations compute.

## What is here

- `index.html` and `media/`: the calendar page, with each open door's video,
  poster and slides
- `doors/<paper>/`: the scripts behind each open door. Each folder's
  README lists the video's cards, how to run it again, and the checks
  against the paper
- `render/`: the scripts shared by all doors, which compose the cards into
  the video and the slides (`render/compose_door.py`)
- `smoke/`: helpers to build the software environments and limit memory use

A new door appears here every morning until 24 December.

The papers' own code
is not copied here. Each door's README says where to get it (its repository or
archive, at the version used).

## Licence

The scripts in this repository are under the MIT licence (`LICENSE`). The
papers' own code and data keep their own licences.

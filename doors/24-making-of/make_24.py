"""Door 24, the making-of: five parts and a Christmas greeting.

I    Highlights: a short clip from each ready door (picture only, dated)
II   The design: the screening, one paper a day, one question per door
III  How each video was made: re-run, checked, rendered, composed and reviewed
IV   Curiosities: most drafts, longest run, biggest job, a one-line fix, a
     match to the last digit
V    In numbers: Claude, code, compute and human effort (results/stats.json,
     made by stats_24.py; re-run both just before 24 Dec)
End  Merry Christmas

No 3D is re-rendered: the clips are trimmed from the ready doors' videos in
overview/video/ (their picture panel only, y = 270-1350), and the cards are
drawn with PIL in the calendar's style: black, DejaVu Sans, pine green, red
and champagne.

Usage: python make_24.py   (writes results/video/24-4x5.mp4, a thumbnail,
results/video/24-4x5-slides/ and results/sheet.png)
"""

import json
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VID = ROOT / "overview" / "video"
IMG = ROOT / "overview" / "img"
OUT = HERE / "results" / "video"
TMP = HERE / "results" / "segments"
W, H, FPS, BAND = 1080, 1350, 30, 270
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
# the calendar page's colours (overview/calendar.html)
BLACK, FG, MUTED = (0, 0, 0), (236, 239, 233), (154, 166, 159)
PINE, PINE_HI = (14, 59, 44), (29, 107, 79)
GOLD, GOLD_DIM, RED = (232, 215, 171), (125, 111, 80), (200, 54, 74)
FADE = 0.15  # s, through black between segments (as the doors)
DRAFT = 11  # for the labels on the version sheets

# Part I: day -> (door id, start in its video in s, draft?): each door's main
# simulation card; a draft door uses its draft video; None = no video yet
HIGHLIGHTS = {
    1: ("ch11", 7.5, False),
    2: ("46", 22.0, False),
    3: ("61", 11.5, False),
    4: ("43", 8.0, False),  # the brain card
    5: ("09", 21.0, False),
    6: ("57", 7.5, False),
    7: ("33", 12.0, False),
    8: ("37", 2.6, False),
    9: ("60", 15.0, False),
    10: ("41", 1.5, False),
    11: ("mri2fem1", 19.0, False),
    12: ("58", 6.5, False),
    13: ("66", 13.8, False),  # the decay card
    14: ("50", 28.0, False),  # the flow fit: the flow magnitude growing
    15: ("40", 7.3, False),
    16: ("53", 1.5, False),
    17: ("30", 1.2, False),
    18: ("65", 13.0, False),
    19: ("25", 24.4, False),  # the four networks in 3D
    20: ("49", 28.8, False),  # the flow card
    21: ("63", 2.5, False),
    22: ("55", 20.5, False),
    23: ("64", 13.0, False),  # the tracer rising in the fluid, 2.5 to 6 h
}
# the rhythm: four of the most striking doors one at a time (not in date
# order), then 2x2, 3x3 and the whole calendar (6 x 4, with door 24's tile)
SINGLES = [(4, 1.0), (6, 1.0), (1, 1.0), (21, 1.0)]
GRIDS = [
    ([5, 9, 13, 16], 2, 1.8),
    ([2, 3, 7, 8, 10, 12, 15, 17, 22], 3, 2.4),
]
CALENDAR = 3.4
PART1 = "I · Every door"
MONTH = "December"

# Part IV candidates: key -> (big, line, detail, door poster id or None, date)
# Sources: the project's records of drafts and runs, the door READMEs,
# stats.json, the frame folders and the videos' durations.
CURIOSITIES = {
    "drafts": (
        "16 drafts",
        "The most for one door.",
        "The brain's response to a heartbeat.",
        "43",
        "4 December",
    ),
    "oldest": (
        "2013",
        "The oldest code in the calendar.",
        "Written for FEniCS 1.2; re-run on FEniCS 2019 with changes to the API only.",
        "09",
        "5 December",
    ),
    "longest": (
        "37 h 39 min",
        "The longest single run, on one core.",
        "A spreading depression wave crossing the cortex, 201 s.",
        "40",
        "15 December",
    ),
    "minute": (
        "2.8 years",
        "for one minute of nine axons firing,",
        "at the pace of the nine-axon run: 20 h 18 min on one core for 50 ms.",
        "30",
        "17 December",
    ),
    "snail": (
        "0.1 mm/s",
        "Slower than a snail.",
        "The spreading depression wave, 0.1 mm/s (about 6 mm per minute); a garden snail crawls about 1 mm/s.",
        "40",
        "15 December",
    ),
    "heartbeat": (
        "11 hours",
        "for one mouse heartbeat, on one core.",
        "About 6.5 min per time step, 100 steps for 0.1 s of a mouse's life.",
        "33",
        "7 December",
    ),
    "tartan": (
        "Tartan, twice",
        "The calendar page tried a tartan background.",
        "Twice. Both times it went back to black, with pine-green doors and a red ribbon.",
        None,
        "",
    ),
    "credits": (
        "Out of credits",
        "Claude Code hit its weekly limit,",
        "in the middle of a session on 19 November. The work went on later that day.",
        None,
        "",
    ),
    "formidable": (
        "No “formidable”",
        "Grand adjectives are not allowed on the cards,",
        "not even where the paper uses them.",
        None,
        "",
    ),
    "crash": (
        "Frame 553 of 630",
        "where a workstation crash stopped a render.",
        "It started again, one job at a time.",
        "09",
        "5 December",
    ),
    "container": (
        "Refused",
        "A published container that today's Docker won't open.",
        "The environment was rebuilt from its package list instead.",
        "40",
        "15 December",
    ),
    "lines": (
        "50 lines",
        "of code for each second of video.",
        "And about 12,800 tokens written by Claude Code per second, over all 24 videos.",
        None,
        "",
    ),
    "frames": (
        "24,350 frames",
        "drawn from computed fields, at least.",
        "Counted in the doors' frame folders; earlier drafts were drawn over.",
        None,
        "",
    ),
    "cores": (
        "64 cores",
        "The biggest job: a whole node.",
        "The brain and its fluid on the fine mesh.",
        "43",
        "4 December",
    ),
    "digit": (
        "12.90 %",
        "Astrocyte swelling: 12.9 % in the paper.",
        "The re-run matches the paper's table to the last digit.",
        "49",
        "20 December",
    ),
}
IN_VIDEO = [
    "oldest",
    "time",
    "snail",
    "longest",
    "drafts",
    "formidable",
    "tartan",
    "credits",
]
LONGER = {"time": 2.8, "snail": 3.2}  # s; the rest 2.2 s


def font(size, path=FONT):
    return ImageFont.truetype(path, size)


def wrap(d, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return [*lines, cur] if cur else lines


def text(d, xy, s, size, fill, width=W - 120, path=FONT, spacing=1.28, anchor="la"):
    f = font(size, path)
    x, y = xy
    for line in wrap(d, s, f, width):
        d.text((x, y), line, font=f, fill=fill, anchor=anchor)
        y += int(size * spacing)
    return y


def headline(d, s, part=None):
    """The top band: a small part label in red, the statement in white."""
    if part:
        d.text((60, 62), part, font=font(28, BOLD), fill=RED)
    text(d, (60, 112), s, 44, FG)


def canvas():
    im = Image.new("RGB", (W, H), BLACK)
    return im, ImageDraw.Draw(im)


def save(im, name):
    p = TMP / f"{name}.png"
    im.save(p)
    return p


def fit(im, box_w, box_h):
    im = im.convert("RGB")
    s = min(box_w / im.width, box_h / im.height)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)


# --- cards -------------------------------------------------------------------
def title_card(name, numeral, title):
    """A calendar door: pine-green tile with a champagne numeral and a red
    ribbon across its corner, the part's title below."""
    im, d = canvas()
    s, x0, y0 = 440, (W - 440) // 2, 330
    d.rounded_rectangle(
        (x0, y0, x0 + s, y0 + s), radius=26, fill=PINE, outline=PINE_HI, width=6
    )
    d.text(
        (W // 2, y0 + s // 2 + 6), numeral, font=font(190, BOLD), fill=GOLD, anchor="mm"
    )
    rib = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(rib).polygon(
        [(s - 170, 0), (s - 110, 0), (s, 110), (s, 170)], fill=(*RED, 255)
    )
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, s - 1, s - 1), radius=26, fill=255)
    im.paste(rib, (x0, y0), Image.composite(rib, Image.new("RGBA", (s, s)), mask))
    d.text((W // 2, y0 + s + 120), title, font=font(60, BOLD), fill=FG, anchor="mm")
    return save(im, name)


def picture_card(name, part, statement, pic, caption=None, box=(960, 900), top=None):
    im, d = canvas()
    headline(d, statement, part)
    p = fit(pic, *box)
    y = top if top is not None else BAND + 40
    im.paste(p, ((W - p.width) // 2, y))
    if caption:
        # a caption over several lines is balanced: the narrowest width that
        # keeps the same number of lines, so no word is left alone
        f, width = font(30), W - 120
        n = len(wrap(d, caption, f, width))
        while n > 1 and len(wrap(d, caption, f, width - 10)) == n:
            width -= 10
        y_cap = min(H - 90, y + p.height + 34)
        text(d, (60, y_cap), caption, 30, MUTED, width=width)
    return save(im, name)


def big_card(
    name,
    part,
    big,
    line,
    detail=None,
    thumb=None,
    accent=GOLD,
    one_line=False,
    tail=None,
):
    """A number card: the big number, one plain line, a muted detail; red and
    green rules; optionally a door's poster with its date."""
    im, d = canvas()
    if part:
        d.text((60, 62), part, font=font(28, BOLD), fill=RED)
    y = 300 if thumb is not None else 470
    if thumb is not None:
        t = fit(Image.open(thumb[0]), 300, 375)
        im.paste(t, (W - 60 - t.width, 150))
        d.rectangle(
            (W - 60 - t.width, 150, W - 61, 149 + t.height), outline=PINE_HI, width=4
        )
        d.text(
            (W - 60 - t.width // 2, 150 + t.height + 34),
            thumb[1],
            font=font(30),
            fill=GOLD,
            anchor="mm",
        )
        y = 620
    d.rectangle((60, y - 40, 180, y - 32), fill=RED)
    d.rectangle((190, y - 40, 250, y - 32), fill=PINE_HI)
    size = 112
    while one_line and size > 72 and d.textlength(big, font=font(size, BOLD)) > W - 120:
        size -= 4
    y = text(d, (60, y), big, size, accent, path=BOLD, spacing=1.1)
    y = text(d, (60, y + 24), line, 46, FG)
    if tail:  # the line's ending, set apart in the accent colour
        y = text(d, (60, y + 6), tail, 46, accent)
    if detail:
        text(d, (60, y + 26), detail, 32, MUTED)
    return save(im, name)


def numbers_card(name, part, rows, detail=None):
    """Two (or more) numbers on one card: each a big number in champagne with
    one plain line under it; red and green rules above the first."""
    im, d = canvas()
    d.text((60, 62), part, font=font(28, BOLD), fill=RED)
    y = 440
    d.rectangle((60, y - 40, 180, y - 32), fill=RED)
    d.rectangle((190, y - 40, 250, y - 32), fill=PINE_HI)
    for k, (big, line) in enumerate(rows):
        if k:
            y += 70
        y = text(d, (60, y), big, 112, GOLD, path=BOLD, spacing=1.1)
        y = text(d, (60, y + 18), line, 46, FG)
    if detail:
        text(d, (60, y + 40), detail, 32, MUTED)
    return save(im, name)


def grid_card(name, part, statement):
    """The 24 doors as on the calendar page: posters where a door has one."""
    s = (ROOT / "overview/calendar.html").read_text()
    posters = {}
    for m in re.finditer(
        r'<a class="tile [a-z]+" href="#[a-z0-9-]+" data-day="(\d+)"[^>]*>(.*?)</a>',
        s,
        flags=re.DOTALL,
    ):
        src = re.search(r'src="([^"?]+)', m.group(2))
        if src:
            posters[int(m.group(1))] = ROOT / "overview" / src.group(1)
    im, d = canvas()
    headline(d, statement, part)
    # 6 x 150 + 5 x 12 = 960 px: 60 px margins on both sides, the tiles 4:5
    cw, ch, gap, x0, y0 = 150, 188, 12, 60, BAND + 60
    for k in range(24):
        r, c = divmod(k, 6)
        x, y = x0 + c * (cw + gap), y0 + r * (ch + gap)
        day = k + 1
        if day in posters and posters[day].exists():
            t = Image.open(posters[day]).convert("RGB").resize((cw, ch), Image.LANCZOS)
            im.paste(t, (x, y))
        else:
            d.rectangle((x, y, x + cw, y + ch), fill=PINE)
        d.rectangle((x, y, x + cw - 1, y + ch - 1), outline=PINE_HI, width=3)
        d.rectangle((x + 8, y + 8, x + 58, y + 46), fill=(0, 0, 0))
        d.text((x + 33, y + 27), str(day), font=font(26, BOLD), fill=GOLD, anchor="mm")
    return save(im, name)


def screening_card(name, part, statement):
    """68 papers and chapters screened; 24 became doors."""
    im, d = canvas()
    headline(d, statement, part)
    n, cols, sz, gap = 68, 10, 70, 18
    x0 = (W - (cols * sz + (cols - 1) * gap)) // 2
    y0 = BAND + 90
    for k in range(n):
        r, c = divmod(k, cols)
        x, y = x0 + c * (sz + gap), y0 + r * (sz + gap)
        chosen = k < 24
        d.rounded_rectangle(
            (x, y, x + sz, y + sz),
            radius=8,
            fill=PINE if chosen else (22, 26, 24),
            outline=GOLD if chosen else (60, 66, 62),
            width=3 if chosen else 2,
        )
    y = y0 + 7 * (sz + gap) + 30
    d.text((60, y), "68 papers and chapters screened", font=font(36), fill=MUTED)
    d.text((60, y + 54), "24 became doors", font=font(36, BOLD), fill=GOLD)
    return save(im, name)


def jobs_card(name, part, statement):
    """The largest runs, from Slurm accounting and the door READMEs."""
    rows = [  # by door date
        ("3 Dec", "molecules carried through the ventricles", "16 cores", "6 h 54 min"),
        ("4 Dec", "brain and fluid, fine mesh", "64 cores", "4 h 16 min"),
        ("6 Dec", "one astrocyte and the space around it", "32 cores", "7 h 52 min"),
        ("7 Dec", "flow around an artery", "16 cores", "about 5 h"),
        ("14 Dec", "a flow fitted to two scans", "1 core", "23 h"),
        ("15 Dec", "a spreading depression wave", "1 core", "37 h 39 min"),
        ("17 Dec", "nine axons, ions and potentials", "1 core", "20 h 18 min"),
    ]
    im, d = canvas()
    headline(d, statement, part)
    y = BAND + 110
    d.rectangle(
        (50, y - 40, W - 50, y + len(rows) * 96 + 10),
        fill=(10, 13, 12),
        outline=(31, 39, 35),
        width=2,
    )
    for day, what, cores, t in rows:
        d.text((80, y), day, font=font(30, MONO), fill=GOLD)
        d.text((240, y), what, font=font(30), fill=FG)
        d.text((240, y + 40), f"{cores} · {t}", font=font(28, MONO), fill=MUTED)
        y += 96
    text(
        d, (60, y + 70), "On the eX3 cluster; shorter runs on a workstation.", 32, MUTED
    )
    return save(im, name)


def time_card(name):
    """Time travel: the slowest and fastest clocks on screen (the doors'
    video.yml slowdown notes: Ch.11's action potential slowed down 1120x;
    the 13 Dec door's 60 model years in a 7.0 s card, 60 x 365.25 x 86400 s / 7 s, about
    2.7e8). A champagne clock above."""
    im, d = canvas()
    d.text((60, 62), "IV · Curiosities", font=font(28, BOLD), fill=RED)
    cx, cy, r = W // 2, 400, 150
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=GOLD, width=8)
    for k in range(12):
        import math

        a = k * math.pi / 6
        r0 = r - (26 if k % 3 == 0 else 16)
        d.line(
            (
                cx + r0 * math.sin(a),
                cy - r0 * math.cos(a),
                cx + (r - 10) * math.sin(a),
                cy - (r - 10) * math.cos(a),
            ),
            fill=GOLD_DIM if k % 3 else GOLD,
            width=4,
        )
    d.line((cx, cy, cx + 70, cy - 70), fill=GOLD, width=10)  # hour hand
    d.line((cx, cy, cx - 20, cy - 115), fill=RED, width=6)  # minute hand
    d.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=GOLD)
    d.rectangle((60, 640, 180, 648), fill=RED)
    d.rectangle((190, 640, 250, 648), fill=PINE_HI)
    y = text(d, (60, 680), "Time travel", 112, GOLD, path=BOLD, spacing=1.1)
    y = text(d, (60, y + 30), "1 Dec · one action potential, 1,120× slower", 44, FG)
    y = text(
        d,
        (60, y + 18),
        "13 Dec · 60 years in 7 seconds, about 270 million× faster",
        44,
        FG,
    )
    return save(im, name)


LADDER_LINES = {  # the line under the snail ladder; C in the video
    # Shakespeare, Romeo and Juliet II.iii (Friar Laurence), MIT text; As You
    # Like It II.vii (Jaques), MIT and Folger texts; checked 19 Nov 2026
    "A": (
        "Wisely and slow; they stumble that run fast.",
        "Shakespeare, Romeo and Juliet",
    ),
    "B": (
        "… creeping like snail / Unwillingly to school.",
        "Shakespeare, As You Like It",
    ),
    "C": (None, None),  # in the video: the line is now the title
}
OBLIQUE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"


def ladder_card(name, line="A"):
    """Slower than a snail: the calendar's flows on a log-scale ladder, as
    the doors show them: the 15 Dec wave 5.78 mm/min, the 3 Dec peak
    27.9 um/s, the 16 Dec awake estimate 1.96 um/s, the 20 Dec largest water
    speed within the astrocytes 34.1 um/min (0.57 um/s); a garden snail about 1 mm/s."""
    import math

    rows = [
        (1000.0, "about 1 mm/s", "a garden snail", None),
        (96.3, "0.1 mm/s", "the spreading depression wave", "15 Dec"),
        (27.9, "28 µm/s", "fluid moved by cilia in the ventricles", "3 Dec"),
        (1.96, "2 µm/s", "net flow along the arteries, awake", "16 Dec"),
        (0.568, "0.6 µm/s", "water inside astrocytes, at most", "20 Dec"),
    ]
    im, d = canvas()
    d.text((60, 62), "IV · Curiosities", font=font(28, BOLD), fill=RED)
    # the title fits one line (as big_card), the subtitle as big_card's line
    title, size = "The brain flows slowly", 84
    while size > 72 and d.textlength(title, font=font(size, BOLD)) > W - 120:
        size -= 2
    y = text(d, (60, 110), title, size, GOLD, path=BOLD, spacing=1.1)
    text(d, (60, y + 24), "Slower than a snail", 46, FG)
    # y of 1 mm/s; px per decade (1 mm/s .. 0.1 um/s at y 1290): rows half a
    # decade apart keep about 45 px between one row's line and the next value
    top, per = 370, 230
    y_of = lambda v: top + (3.0 - math.log10(v)) * per
    ax = 250
    d.line((ax, top - 20, ax, y_of(0.1) + 10), fill=GOLD_DIM, width=4)
    for v, lab in [
        (1000, "1 mm/s"),
        (100, "100 µm/s"),
        (10, "10 µm/s"),
        (1, "1 µm/s"),
        (0.1, "0.1 µm/s"),
    ]:
        y = y_of(v)
        d.line((ax - 18, y, ax, y), fill=GOLD, width=4)
        d.text((ax - 28, y), lab, font=font(24), fill=GOLD_DIM, anchor="rm")
    for v, val, what, day in rows:
        y = y_of(v)
        col = RED if day is None else GOLD
        d.ellipse((ax - 12, y - 12, ax + 12, y + 12), fill=col)
        d.text((ax + 40, y - 20), val, font=font(40, BOLD), fill=col, anchor="lm")
        sub = what if day is None else f"{day} · {what}"
        d.text((ax + 40, y + 22), sub, font=font(28), fill=FG, anchor="lm")
    q, who = LADDER_LINES[line]
    if q:
        d.text((60, 1160), q, font=font(36, OBLIQUE), fill=GOLD)
    if who:
        d.text((60, 1214), who, font=font(24), fill=GOLD_DIM)
    return save(im, name)


# A message from the human: candidate quotes, wording checked 19 Nov 2026,
# line breaks as in the verse. Shakespeare: As You Like It against the Folger
# edition (folger.edu, II.i, Duke Senior); the others against the MIT complete
# works (shakespeare.mit.edu): A Midsummer Night's Dream V.i (Theseus; the
# line begins "And as imagination"), Hamlet I.v (Hamlet), The Rape of Lucrece
# (Lucrece), The Merchant of Venice V.i (Portia). Maclean: the closing lines
# of the novella (1976), read by Robert Redford as narrator of his 1992 film;
# two sentences between them left out. Eiseley: The Immense Journey (1957),
# "The Flow of the River", p. 15. Williams: The Glass Menagerie, scene 7
# (Tom), mid-sentence.
MESSAGES = [
    (
        "And this our life, exempt from public haunt,\nFinds tongues in trees, books in the running brooks,\nSermons in stones, and good in everything.",
        "William Shakespeare, As You Like It (II.i)",
        False,
    ),
    (
        "… as imagination bodies forth\nThe forms of things unknown, the poet's pen\nTurns them to shapes and gives to airy nothing\nA local habitation and a name.",
        "William Shakespeare, A Midsummer Night's Dream (V.i)",
        False,
    ),
    (
        "There are more things in heaven and earth, Horatio,\nThan are dreamt of in your philosophy.",
        "William Shakespeare, Hamlet (I.v)",
        False,
    ),
    (
        "The river was cut by the world's great flood and runs over rocks from the basement of time. … I am haunted by waters.",
        "Norman Maclean, A River Runs Through It, 1976 (Robert Redford's film, 1992)",
        False,
    ),
    (
        "If there is magic on this planet,\nit is contained in water.",
        "Loren Eiseley, The Immense Journey, 1957",
        False,
    ),
    (
        "Time's glory is to calm contending kings,\nTo unmask falsehood and bring truth to light",
        "William Shakespeare, The Rape of Lucrece",
        False,
    ),
    (
        "How far that little candle throws his beams!\nSo shines a good deed in a naughty world.",
        "William Shakespeare, The Merchant of Venice (V.i)",
        True,
    ),
    (
        "… time is the longest distance\nbetween two places.",
        "Tennessee Williams, The Glass Menagerie (scene 7)",
        False,
    ),
]


MESSAGES2 = [
    MESSAGES[0],
    (
        "We shall not cease from exploration\nAnd the end of all our exploring\nWill be to arrive where we started\nAnd know the place for the first time.",
        "T. S. Eliot, “Little Gidding”, Four Quartets, 1942",
        False,
    ),
    (
        "I will honour Christmas in my heart, and try to keep it all the year. I will live in the Past, the Present, and the Future.",
        "Charles Dickens, A Christmas Carol, 1843",
        False,
    ),
    (
        "My bounty is as boundless as the sea,\nMy love as deep; the more I give to thee,\nThe more I have, for both are infinite.",
        "William Shakespeare, Romeo and Juliet (II.ii)",
        False,
    ),
    (
        "So long as men can breathe or eyes can see,\nSo long lives this, and this gives life to thee.",
        "William Shakespeare, Sonnet 18",
        False,
    ),
    (
        "O, wonder!\nHow many goodly creatures are there here!\nHow beauteous mankind is! O brave new world,\nThat has such people in't!",
        "William Shakespeare, The Tempest (V.i)",
        False,
    ),
    (
        "Make voyages! — Attempt them! — there's nothing else …",
        "Tennessee Williams, Camino Real, 1953",
        False,
    ),
]


# Closing-quote candidates, sheet 3: The Tempest and Puck (A Midsummer
# Night's Dream). Wording as in the MIT complete works (shakespeare.mit.edu),
# checked 19 Nov 2026; the Folger text differs in punctuation in places (MND
# epilogue "Think but this and all is mended:"; "the Earth"; Caliban "Be not
# afeard. The isle ... airs that give delight").
MESSAGES3 = [
    (
        "1",
        "If we shadows have offended,\nThink but this, and all is mended,\nThat you have but slumber'd here\nWhile these visions did appear.",
        "William Shakespeare, A Midsummer Night's Dream (V.i, Puck's epilogue)",
    ),
    (
        "2",
        "Give me your hands, if we be friends,\nAnd Robin shall restore amends.",
        "William Shakespeare, A Midsummer Night's Dream (V.i, Puck's epilogue)",
    ),
    (
        "3",
        "I'll put a girdle round about the earth\nIn forty minutes.",
        "William Shakespeare, A Midsummer Night's Dream (II.i, Puck)",
    ),
    (
        "4a",
        "Our revels now are ended.",
        "William Shakespeare, The Tempest (IV.i, Prospero)",
    ),
    (
        "4b",
        "Our revels now are ended. …\nWe are such stuff\nAs dreams are made on, and our little life\nIs rounded with a sleep.",
        "William Shakespeare, The Tempest (IV.i, Prospero)",
    ),
    (
        "5",
        "What's past is prologue.",
        "William Shakespeare, The Tempest (II.i, Antonio)",
    ),
    (
        "6",
        "Be not afeard; the isle is full of noises,\nSounds and sweet airs, that give delight and hurt not.",
        "William Shakespeare, The Tempest (III.ii, Caliban)",
    ),
    (
        "7",
        "Merrily, merrily shall I live now\nUnder the blossom that hangs on the bough.",
        "William Shakespeare, The Tempest (V.i, Ariel)",
    ),
    (
        "8",
        "As you from crimes would pardon'd be,\nLet your indulgence set me free.",
        "William Shakespeare, The Tempest (Epilogue, Prospero)",
    ),
]

# the closing quote, picked 19 Nov (sheet 3, no. 5); short, so set large
CLOSING = ("What's past is prologue.", "Shakespeare, The Tempest", False)
CLOSING_LINES = ["What's past", "is prologue."]  # broken at the phrase


def candle(d, cx, cy, s=1.0):
    """A small champagne candle with its flame (for the candle quote)."""
    import math

    w, h = 26 * s, 90 * s
    d.rounded_rectangle(
        (cx - w / 2, cy, cx + w / 2, cy + h), radius=6 * s, fill=GOLD_DIM
    )
    d.line((cx, cy - 4 * s, cx, cy - 14 * s), fill=MUTED, width=max(2, int(3 * s)))
    pts = []
    for k in range(40):
        t = 2 * math.pi * k / 40
        r = 16 * s * (1 - 0.55 * (1 + math.sin(t)) / 2)
        pts.append((cx + r * math.cos(t), cy - 30 * s - 22 * s * math.sin(t) - 8 * s))
    d.polygon(pts, fill=GOLD)


def message_card(name, k, two_lines=None):
    """The closing quote, large, with its source small (no heading)."""
    q, who, has_candle = MESSAGES[k] if isinstance(k, int) else k
    im, d = canvas()
    if "\n" not in q and len(q) <= 32 and not has_candle:
        # a short line: large, centred, calm, in one or two lines
        size = 104
        f = font(size)
        rows = wrap(d, q, f, W - 180) if two_lines is None else two_lines
        lh = int(size * 1.3)
        y = 640 - (len(rows) * lh) // 2
        for ln in rows:
            d.text((W // 2, y), ln, font=f, fill=FG, anchor="mt")
            y += lh
        d.rectangle((W // 2 - 50, y + 40, W // 2 + 50, y + 45), fill=GOLD_DIM)
        d.text((W // 2, y + 80), who, font=font(32), fill=GOLD, anchor="mt")
        return save(im, name)
    if has_candle:
        candle(d, W // 2, 260, 1.1)
    # large, calm type: a left-aligned verse block; a line too long for the
    # width continues on the next line, indented, as verse is usually set
    size, x0 = 46, 90
    ind = 44 if "\n" in q else 0  # prose wraps flush; verse indents
    f = font(size)
    rows = []
    for line in q.split("\n"):
        parts = wrap(d, line, f, W - 2 * x0)
        rows += [(parts[0], 0)] + [(p_, ind) for p_ in parts[1:]]
    lh = int(size * 1.5)
    y = 420 if has_candle else max(300, 660 - len(rows) * lh // 2)
    for ln, dx in rows:
        d.text((x0 + dx, y), ln, font=f, fill=FG)
        y += lh
    d.rectangle((x0, y + 36, x0 + 100, y + 41), fill=GOLD_DIM)
    text(d, (x0, y + 70), who, 28, GOLD, width=W - 2 * x0)
    return save(im, name)


SPARKLES = [  # (x, y, size, phase): outside the text, calm
    (170, 300, 22, 0.0),
    (900, 270, 18, 1.7),
    (110, 820, 16, 3.1),
    (980, 880, 24, 0.9),
    (300, 1050, 14, 2.4),
    (780, 1120, 18, 4.0),
    (540, 1200, 12, 5.2),
    (960, 560, 14, 2.0),
    (120, 560, 12, 4.6),
    (520, 300, 10, 3.6),
]
SPARKLES_B = SPARKLES + [
    (240, 420, 10, 1.2),
    (850, 420, 12, 5.6),
    (420, 900, 10, 0.4),
    (660, 960, 14, 2.9),
    (60, 1150, 12, 1.9),
    (1020, 1180, 10, 3.3),
    (700, 230, 12, 4.8),
    (380, 230, 14, 0.7),
]


def bow(d, cx, cy, s=1.0):
    """A red ribbon bow (the calendar's red), two loops, a knot, two tails."""
    dark = (150, 36, 52)
    for sx in (-1, 1):
        d.ellipse(
            (
                cx + sx * 20 * s - (90 * s if sx < 0 else 0),
                cy - 50 * s,
                cx + sx * 20 * s + (90 * s if sx > 0 else 0),
                cy + 40 * s,
            ),
            fill=RED,
            outline=dark,
            width=max(2, int(4 * s)),
        )
        d.polygon(
            [
                (cx + sx * 10 * s, cy + 10 * s),
                (cx + sx * 70 * s, cy + 130 * s),
                (cx + sx * 40 * s, cy + 120 * s),
                (cx + sx * 25 * s, cy + 140 * s),
                (cx - sx * 5 * s, cy + 20 * s),
            ],
            fill=RED,
            outline=dark,
        )
    d.rounded_rectangle(
        (cx - 22 * s, cy - 26 * s, cx + 22 * s, cy + 26 * s),
        radius=8 * s,
        fill=RED,
        outline=dark,
        width=max(2, int(3 * s)),
    )


def sparkle(layer, x, y, r, a):
    """A soft four-point champagne sparkle with alpha a (0..1)."""
    from PIL import ImageFilter

    g = Image.new("RGBA", (int(4 * r), int(4 * r)), (0, 0, 0, 0))
    gd = ImageDraw.Draw(g)
    c = 2 * r
    gd.ellipse(
        (c - r * 0.9, c - r * 0.9, c + r * 0.9, c + r * 0.9), fill=(*GOLD, int(70 * a))
    )
    g = g.filter(ImageFilter.GaussianBlur(r * 0.35))
    gd = ImageDraw.Draw(g)
    k = 0.22 * r
    gd.polygon(
        [
            (c, c - 1.6 * r),
            (c + k, c - k),
            (c + 1.6 * r, c),
            (c + k, c + k),
            (c, c + 1.6 * r),
            (c - k, c + k),
            (c - 1.6 * r, c),
            (c - k, c - k),
        ],
        fill=(*GOLD, int(255 * a)),
    )
    layer.alpha_composite(g, (int(x - c), int(y - c)))


SIGNOFF = "xoxo Marie"


def end_frame(t, version="A"):
    """Merry Christmas between the red and green bands, a bow at the top and
    sparkles that twinkle slowly (period 2.25 s: two calm cycles over the
    4.5 s card), at time t."""
    import math

    im = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 18), fill=RED)
    d.rectangle((0, 18, W, 30), fill=PINE_HI)
    d.rectangle((0, H - 30, W, H - 18), fill=PINE_HI)
    d.rectangle((0, H - 18, W, H), fill=RED)
    if version == "A":
        d.rectangle(
            (W // 2 - 14, 0, W // 2 + 14, 110), fill=RED
        )  # the ribbon down to the bow
        bow(d, W // 2, 120, 0.9)
    else:
        d.polygon(
            [(W - 230, 0), (W - 150, 0), (W, 150), (W, 230)], fill=RED
        )  # a corner ribbon
        bow(d, W - 140, 140, 1.15)
    d.text((W // 2, 520), "Merry", font=font(150, BOLD), fill=GOLD, anchor="mm")
    d.text((W // 2, 690), "Christmas", font=font(150, BOLD), fill=GOLD, anchor="mm")
    d.text((W // 2, 840), SIGNOFF, font=font(60, OBLIQUE), fill=FG, anchor="mm")
    for x, y, r, ph in SPARKLES if version == "A" else SPARKLES_B:
        a = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(2 * math.pi * t / 2.25 + ph))
        sparkle(im, x, y, r, a)
    return im.convert("RGB")


def _flame(im, cx, by, s, t):
    """A soft flame (red, gold, champagne) with a glow; t sets a slow,
    subtle flicker (a few per cent in height)."""
    import math

    from PIL import ImageFilter

    k = (
        1.0
        + 0.04 * math.sin(2 * math.pi * t / 1.7)
        + 0.02 * math.sin(2 * math.pi * t / 0.9 + 1.0)
    )
    glow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse(
        (cx - 170 * s, by - 230 * s, cx + 170 * s, by + 40 * s), fill=(*RED, 70)
    )
    im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(60 * s)))
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for col, w, h in [(RED, 95, 200), ((226, 140, 60), 70, 160), (GOLD, 42, 110)]:
        pts = []
        for j in range(48):
            a = 2 * math.pi * j / 48
            r = w * s * (1 - 0.5 * (1 + math.sin(a)) / 2)
            pts.append(
                (
                    cx + r * math.cos(a),
                    by - 0.45 * h * s * k - 0.55 * h * s * k * math.sin(a),
                )
            )
        ld.polygon(pts, fill=(*col, 235))
    im.alpha_composite(layer.filter(ImageFilter.GaussianBlur(3 * s)))


def birch_logs(d, cx, by, s=1.0):
    """Three birch logs: white bark, dark marks, pale cut ends."""
    for dx, dy, ln in [(-118, 0, 210), (118, 0, 210), (0, -60, 250)]:
        x0, x1 = cx + dx * s - ln * s / 2, cx + dx * s + ln * s / 2
        y0, y1 = by + dy * s - 30 * s, by + dy * s + 30 * s
        d.rounded_rectangle((x0, y0, x1, y1), radius=28 * s, fill=(226, 222, 210))
        for m in range(5):
            mx = x0 + (0.15 + 0.17 * m) * (x1 - x0)
            d.line(
                (mx, y0 + 12 * s, mx + 26 * s, y0 + 12 * s),
                fill=(40, 38, 34),
                width=max(2, int(5 * s)),
            )
            d.line(
                (mx + 12 * s, y1 - 14 * s, mx + 32 * s, y1 - 14 * s),
                fill=(70, 66, 58),
                width=max(2, int(4 * s)),
            )
        d.ellipse(
            (x1 - 30 * s, y0, x1 + 10 * s, y1),
            fill=(214, 190, 140),
            outline=(150, 120, 80),
            width=max(2, int(3 * s)),
        )


def roast_dish(d, cx, cy, s=1.0):
    """A roasting dish with a scored, golden pork-belly roast (ribbe)."""
    d.rounded_rectangle(
        (cx - 260 * s, cy - 20 * s, cx + 260 * s, cy + 110 * s),
        radius=36 * s,
        fill=(60, 62, 66),
        outline=(110, 112, 118),
        width=max(2, int(5 * s)),
    )
    d.rounded_rectangle(
        (cx - 210 * s, cy - 80 * s, cx + 210 * s, cy + 40 * s),
        radius=30 * s,
        fill=(196, 128, 62),
    )
    for j in range(9):
        x = cx - 180 * s + j * 45 * s
        d.line(
            (x, cy - 70 * s, x + 20 * s, cy + 30 * s),
            fill=(150, 88, 38),
            width=max(2, int(4 * s)),
        )
    d.rounded_rectangle(
        (cx - 210 * s, cy - 80 * s, cx + 210 * s, cy - 55 * s),
        radius=12 * s,
        fill=(232, 182, 110),
    )
    for j, x in enumerate((-90, 0, 90)):  # steam
        d.arc(
            (cx + (x - 30) * s, cy - 200 * s, cx + (x + 30) * s, cy - 110 * s),
            200,
            340,
            fill=GOLD_DIM,
            width=max(2, int(4 * s)),
        )


COUNT = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def energy_words(version, kwh):
    """The energy card's text for kwh (stats.json's energy_kwh "about", the
    same number as on the compute card): birch at about 4.25 kWh per kg, a
    ribbe roast about 4 kWh."""
    if version == "A":
        return (
            f"About {kwh} kWh",
            "Roughly the warmth of a birch-log fire on Christmas Eve.",
            f"about {max(1, round(kwh / 4.25))} kg of birch logs, an evening by the fire",
        )
    roasts = COUNT.get(max(1, round(kwh / 4)), str(round(kwh / 4)))
    return (
        f"About {kwh} kWh",
        f"Roughly {roasts} Christmas Eve ribbe roast{'s' if roasts != 'one' else ''} in the oven.",
        "about 3 hours at 200–230 °C each, about 4 kWh a roast",
    )


def energy_frame(t, version="A", kwh=12):
    """The energy card: a small cozy drawing, then the number and its
    comparison (the assumptions are in stats_24.py)."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    d = ImageDraw.Draw(im)
    d.text((60, 62), "V · In numbers", font=font(28, BOLD), fill=RED)
    if version == "A":
        birch_logs(d, W // 2, 560, 1.0)
        _flame(im, W // 2, 490, 1.0, t)
        d = ImageDraw.Draw(im)
    else:
        roast_dish(d, W // 2, 470, 1.0)
    big, line, detail = energy_words(version, kwh)
    y = 760
    d.rectangle((60, y - 40, 180, y - 32), fill=RED)
    d.rectangle((190, y - 40, 250, y - 32), fill=PINE_HI)
    y = text(d, (60, y), big, 112, GOLD, path=BOLD, spacing=1.1)
    y = text(d, (60, y + 24), line, 46, FG)
    text(d, (60, y + 26), detail, 32, MUTED)
    return im.convert("RGB")


def energy_clip(name, dur, version="A", kwh=12):
    fd = TMP / f"{name}_frames"
    fd.mkdir(parents=True, exist_ok=True)
    for old in fd.glob("f*.png"):  # a shorter clip must not pick up old frames
        old.unlink()
    n = round(dur * FPS)
    for k in range(n):
        energy_frame(k / FPS, version, kwh).save(fd / f"f{k:04d}.png")
    out = TMP / f"{name}.mp4"
    run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(fd / "f%04d.png"),
            "-vf",
            fades(dur),
            *ENC,
            str(out),
        ]
    )
    return out, fd / f"f{n // 2:04d}.png"


def end_clip(name, dur, version="A"):
    fd = TMP / f"{name}_frames"
    fd.mkdir(parents=True, exist_ok=True)
    for old in fd.glob("f*.png"):  # a shorter clip must not pick up old frames
        old.unlink()
    n = round(dur * FPS)
    for k in range(n):
        end_frame(k / FPS, version).save(fd / f"f{k:04d}.png")
    out = TMP / f"{name}.mp4"
    run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(fd / "f%04d.png"),
            "-vf",
            f"fade=t=in:st=0:d={FADE}",
            *ENC,
            str(out),
        ]
    )
    return out, fd / f"f{n // 2:04d}.png"


# --- video -------------------------------------------------------------------
def run(cmd):
    subprocess.run(["nice", "-n", "10", *cmd], check=True, capture_output=True)


ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]
ENC += ["-r", str(FPS), "-threads", "2", "-an"]


def fades(dur):
    return f"fade=t=in:st=0:d={FADE},fade=t=out:st={dur - FADE:.3f}:d={FADE}"


def still(name, png, dur, pause=0.0, fade_in=FADE):
    """A card shown for dur seconds. For the closing quote: black for `pause`
    seconds first, then a slower fade-in (fade_in seconds, part of dur)."""
    out = TMP / f"{name}.mp4"
    fade = f"fade=t=in:st={pause}:d={fade_in},fade=t=out:st={pause + dur - FADE:.3f}:d={FADE}"
    run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-t",
            f"{pause + dur}",
            "-i",
            str(png),
            "-vf",
            f"scale={W}:{H},{fade}",
            *ENC,
            str(out),
        ]
    )
    return out


def door_tile(name, day, size, note=None):
    """A closed calendar door (no video yet, or door 24): pine green, the day
    in champagne, a red ribbon across the corner."""
    im = Image.new("RGB", (size, size), BLACK)
    d = ImageDraw.Draw(im)
    r = max(6, size // 16)
    d.rounded_rectangle(
        (0, 0, size - 1, size - 1),
        radius=r,
        fill=PINE,
        outline=PINE_HI,
        width=max(2, size // 60),
    )
    d.text(
        (size // 2, size // 2),
        str(day),
        font=font(size // 2, BOLD),
        fill=GOLD,
        anchor="mm",
    )
    s = size
    d.polygon([(s * 0.62, 0), (s * 0.75, 0), (s, s * 0.25), (s, s * 0.38)], fill=RED)
    if note:
        d.text(
            (size // 2, size * 0.82),
            note,
            font=font(max(12, size // 12)),
            fill=MUTED,
            anchor="mm",
        )
    return save(im, name)


def card_end(door, t0, draft=False):
    """The end (s) of the card that t0 falls in, from the door's video.yml
    (video cards in order), less a fade, so a clip never runs into the next
    card; it holds its last frame instead."""
    import yaml

    # a door may have a newer card spec than its published video (a draft in
    # progress): use the spec whose length matches the video's
    vid = VID / (f"{door}-draft-4x5.mp4" if draft else f"{door}-4x5.mp4")
    length = float(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration"]
            + ["-of", "csv=p=0", str(vid)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )

    def total(spec):
        return sum(c.get("dur", 0) for c in spec["cards"] if c.get("video", True))

    specs = [
        yaml.safe_load(y.read_text())
        for y in sorted(ROOT.glob(f"doors/{door}-*/video*.yml"))
    ]
    spec = min(specs, key=lambda sp: abs(total(sp) - length))
    t = 0.0
    for c in spec["cards"]:
        if c.get("video", True) is False:
            continue
        if t <= t0 < t + c.get("dur", 0):
            return t + c["dur"] - 0.2
        t += c.get("dur", 0)
    return t0 + 10.0


def grid_clip(name, days, cols, dur, title, gap=None):
    """Doors side by side, each playing its main card (picture panel only),
    each labelled with its date; cols x rows tiles centred in the panel."""
    rows = (len(days) + cols - 1) // cols
    gap = gap if gap is not None else (20 if cols <= 2 else 12)
    # the date sits in a strip under each tile, never over a door's picture
    lab = 0 if len(days) == 1 else (40 if cols <= 2 else 32 if cols == 3 else 26)
    size = min((W - (cols - 1) * gap) // cols, (W - (rows - 1) * gap) // rows - lab)
    gw = cols * size + (cols - 1) * gap
    gh = rows * (size + lab) + (rows - 1) * gap
    x0, y0 = (W - gw) // 2, BAND + (W - gh) // 2
    inputs, chains = [], []
    labels = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(labels)
    ld.text((60, 62), PART1, font=font(28, BOLD), fill=RED)
    ld.text((60, 112), title, font=font(60, BOLD), fill=GOLD)
    lf = font(max(16, lab - 10), BOLD) if lab else None
    pos = []
    for k, day in enumerate(days):
        r, c = divmod(k, cols)
        x, y = x0 + c * (size + gap), y0 + r * (size + lab + gap)
        pos.append((x, y))
        h = HIGHLIGHTS.get(day)
        i = sum(1 for a in inputs if a == "-i")  # this input's index
        if day == 24 or h is None:
            png = door_tile(
                f"tile{day}_{size}", day, size, note=None if day == 24 else "coming"
            )
            inputs += ["-loop", "1", "-t", f"{dur}", "-i", str(png)]
            chains.append(f"[{i}:v]scale={size}:{size},setsar=1[t{k}]")
        else:
            door, t0, draft = h
            f = VID / (f"{door}-draft-4x5.mp4" if draft else f"{door}-4x5.mp4")
            play = max(0.3, min(dur, card_end(door, t0, draft) - t0))
            inputs += ["-ss", f"{t0}", "-t", f"{play:.2f}", "-i", str(f)]
            chains.append(
                f"[{i}:v]setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={dur},"
                f"trim=duration={dur},crop={W}:{W}:0:{BAND},scale={size}:{size},setsar=1[t{k}]"
            )
        if lab:  # the date in the strip under the tile
            ld.text((x + 2, y + size + 4), f"{day} Dec", font=lf, fill=GOLD)
    lab = save(labels, f"{name}_labels")
    n_in = sum(1 for a in inputs if a == "-i")
    inputs += ["-loop", "1", "-t", f"{dur}", "-i", str(lab)]
    graph = [f"color=c=black:s={W}x{H}:r={FPS}:d={dur}[b0]", *chains]
    for k, (x, y) in enumerate(pos):
        graph.append(f"[b{k}][t{k}]overlay={x}:{y}:shortest=0[b{k + 1}]")
    graph.append(f"[b{len(pos)}][{n_in}:v]overlay=0:0,{fades(dur)}[o]")
    out = TMP / f"{name}.mp4"
    run(
        ["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(graph)]
        + ["-map", "[o]", "-t", f"{dur}", *ENC, str(out)]
    )
    return out


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    st = json.loads((HERE / "results/stats.json").read_text())
    kwh = st["energy_kwh"]["about"]  # on the compute card and the energy card
    poster = lambda i: IMG / f"{i}-door-4x5.jpg"
    segs, slides = [], []

    def add_still(name, png, dur, **fade):
        segs.append(still(name, png, dur, **fade))
        slides.append(png)

    # I · Every door
    add_still("p1", title_card("p1", "I", "Every door"), 1.0)
    for day, dur in SINGLES:
        segs.append(grid_clip(f"s{day}", [day], 1, dur, f"{day} {MONTH}"))
    for k, (days, cols, dur) in enumerate(GRIDS):
        title = "Every door"
        segs.append(grid_clip(f"g{k}", days, cols, dur, title))
    segs.append(grid_clip("cal", list(range(1, 25)), 6, CALENDAR, f"1–24 {MONTH}"))
    # II · The design
    add_still("p2", title_card("p2", "II", "The design"), 1.3)
    add_still(
        "d1",
        screening_card(
            "d1",
            "II · The design",
            "It started with the full publication list, screened for open code and data.",
        ),
        3.0,
    )
    add_still(
        "d2",
        grid_card(
            "d2",
            "II · The design",
            "One paper a day, each re-run from its published code.",
        ),
        3.2,
    )
    add_still(
        "d3",
        picture_card(
            "d3",
            "II · The design",
            "One question per door, about 30 seconds, one statement per card.",
            Image.open(IMG / "53-slides.jpg"),
            caption="Each door also comes as a carousel of slides (16 Dec shown).",
        ),
        3.0,
    )
    # III · How each video was made
    add_still("p3", title_card("p3", "III", "How each video was made"), 1.3)
    add_still(
        "m1",
        jobs_card("m1", "III · Making a video", "The published code, run again."),
        2.8,
    )
    chk = Image.open(
        ROOT / "doors/30-knp-emi-axons/results/video/30-4x5-slides/slide08.png"
    ).crop((0, BAND, W, H))
    add_still(
        "m2",
        picture_card(
            "m2",
            "III · Making a video",
            "The results checked against the paper.",
            chk,
            box=(980, 980),
        ),
        2.8,
    )
    fr = json.loads(
        (ROOT / "doors/57-emix-solver/results/frames/frames.json").read_text()
    )["frames"]
    idx = [k for k, f in enumerate(fr) if f.get("phase") == "fields"]
    frame = Image.open(
        ROOT
        / f"doors/57-emix-solver/results/frames/f{idx[int(0.6 * len(idx))]:04d}.png"
    )
    add_still(
        "m3",
        picture_card(
            "m3",
            "III · Making a video",
            "Frames drawn from the computed fields.",
            frame,
            box=(980, 980),
        ),
        2.8,
    )
    add_still(
        "m4",
        picture_card(
            "m4",
            "III · Making a video",
            "Cards composed, then reviewed in drafts.",
            Image.open(IMG / "53-d12-card1-sheet.jpg"),
            caption="About 180 drafts in all, and about 90 rounds of versions side by side.",
        ),
        3.0,
    )
    # IV · Curiosities: the ones in the video (CURIOSITIES, IN_VIDEO)
    add_still("p4", title_card("p4", "IV", "Curiosities"), 1.2)
    cur_cards = {}
    for key, (big, line, detail, door, date) in CURIOSITIES.items():
        th = (poster(door), date) if door else None
        cur_cards[key] = big_card(
            f"q_{key}",
            "IV · Curiosities",
            big,
            line,
            detail,
            thumb=th,
            one_line=key == "formidable",
        )
    cur_cards["time"] = time_card("q_time")
    cur_cards["snail"] = ladder_card("q_snail", "C")
    for key in IN_VIDEO:
        add_still(f"q_{key}", cur_cards[key], LONGER.get(key, 2.2))
    # V · In numbers (results/stats.json)
    add_still("p5", title_card("p5", "V", "In numbers"), 1.3)
    c, h, code = st["claude"], st["human"], st["code"]
    # Claude Code and the code on one card
    add_still(
        "n1",
        numbers_card(
            "n1",
            "V · In numbers",
            [
                (
                    f"{c['output_tokens'] / 1e6:.0f} million",
                    (
                        "tokens written by Claude Code, about as much text as "
                        f"{c['novels']} novels"
                    ),
                ),
                (f"{round(code['lines'], -3):,}", "lines of code"),
            ],
        ),
        2.6,
    )
    add_still(
        "n3",
        big_card(
            "n3",
            "V · In numbers",
            f"{st['ex3_core_hours']:,.0f} core-hours",
            f"on eX3 in {st['ex3_jobs']} jobs, plus about "
            f"{st['workstation_core_hours']:.0f} on a workstation and "
            f"{st['render_hours']:.0f} hours of rendering,",
            tail=f"which corresponds to about {kwh} kWh.",
        ),
        2.6,
    )
    # energy, about: eX3 AMD EPYC nodes at
    # their CPUs' TDP per core + 30-60 % for memory and board, PUE 1.3-1.5;
    # the workstation (a laptop) about 0.5-0.9 kWh; Claude's own inference
    # energy is not public and is left out
    seg_e, png_e = energy_clip("n3e", 2.4, "A", kwh)
    segs.append(seg_e)
    slides.append(png_e)
    add_still(
        "n4",
        big_card(
            "n4",
            "V · In numbers",
            f"{h['messages']:,} messages",
            f"from a human, over {h['days']} days",
            f"as of {st['as_of']}",
            accent=RED,
        ),
        2.2,
    )
    # the closing quote: a pause in black, then a slow fade-in; fully readable
    # for 3.2 s after the 1.2 s fade
    add_still(
        "msg", message_card("msg", CLOSING, CLOSING_LINES), 4.4, pause=0.8, fade_in=1.2
    )
    # the end card, animated (bow and sparkles); its middle frame is the slide
    segs_end, end_png = end_clip("end", 4.5, "A")
    segs.append(segs_end)
    slides.append(end_png)
    # the sheets: the human's message (5 quotes) and the end card (A, B)
    msgs = [
        Image.open(message_card(f"msg{k}", k)).resize((360, 450))
        for k in range(len(MESSAGES))
    ]
    ms = Image.new("RGB", (4 * 366, 2 * 490), (40, 40, 40))
    md = ImageDraw.Draw(ms)
    for k, e in enumerate(msgs):
        x, y = (k % 4) * 366, (k // 4) * 490
        ms.paste(e, (x, y))
        md.text(
            (x + 6, y + 458),
            f"({k + 1})",
            font=font(22, BOLD),
            fill=MUTED,
        )
    ms.save(HERE / "results" / "message_sheet.png")
    ends = [end_frame(0.6, v).resize((432, 540)) for v in ("A", "B")]
    es = Image.new("RGB", (2 * 438, 580), (40, 40, 40))
    ed = ImageDraw.Draw(es)
    for k, e in enumerate(ends):
        es.paste(e, (k * 438, 0))
        ed.text(
            (k * 438 + 6, 548),
            (
                f"A, calmer: in draft {DRAFT}"
                if k == 0
                else "B, a corner bow, more sparkles"
            ),
            font=font(22, BOLD),
            fill=GOLD if k == 0 else MUTED,
        )
    es.save(HERE / "results" / "endcard_sheet.png")
    ens = [energy_frame(0.5, v, kwh).resize((432, 540)) for v in ("A", "B")]
    ns = Image.new("RGB", (2 * 438, 580), (40, 40, 40))
    nd = ImageDraw.Draw(ns)
    for k, e in enumerate(ens):
        ns.paste(e, (k * 438, 0))
        nd.text(
            (k * 438 + 6, 548),
            (
                f"A, a birch-log fire: in draft {DRAFT}"
                if k == 0
                else "B, Christmas Eve ribbe"
            ),
            font=font(22, BOLD),
            fill=GOLD if k == 0 else MUTED,
        )
    ns.save(HERE / "results" / "energy_sheet.png")
    lads = [
        Image.open(ladder_card(f"q_snail_{v}", v)).resize((432, 540)) for v in "ABC"
    ]
    lsh = Image.new("RGB", (3 * 438, 580), (40, 40, 40))
    lsd = ImageDraw.Draw(lsh)
    for k, e in enumerate(lads):
        lsh.paste(e, (k * 438, 0))
        lsd.text(
            (k * 438 + 6, 548),
            "ABC"[k] + (f"  in draft {DRAFT}" if k == 2 else ""),
            font=font(22, BOLD),
            fill=GOLD if k == 2 else MUTED,
        )
    lsh.save(HERE / "results" / "ladder_sheet.png")

    lst = TMP / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in segs))
    video = OUT / "24-4x5.mp4"
    run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst)]
        + ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest"]
        + ["-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", str(video)]
    )
    run(
        [
            "ffmpeg",
            "-y",
            "-sseof",
            "-1.0",  # the thumbnail: the Merry Christmas end card
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(OUT / "24-4x5.thumb.jpg"),
        ]
    )
    # the carousel: the cards as slides (highlights as one grid slide)
    sd = OUT / "24-4x5-slides"
    sd.mkdir(exist_ok=True)
    for old in sd.glob("slide*.png"):
        old.unlink()
    grid = Image.new("RGB", (W, H), BLACK)
    gd = ImageDraw.Draw(grid)
    gd.text((60, 62), PART1, font=font(28, BOLD), fill=RED)
    text(gd, (60, 112), "One moment from each door.", 44, FG)
    for k, day in enumerate(range(1, 25)):
        r, cc = divmod(k, 4)
        h = HIGHLIGHTS.get(day)
        x, y = 60 + cc * 245, 250 + r * 175
        if day == 24 or h is None:
            t = Image.open(door_tile(f"st{day}", day, 165)).convert("RGB")
        else:
            door, t0, draft = h
            f = TMP / f"h{day}.png"
            vid = VID / (f"{door}-draft-4x5.mp4" if draft else f"{door}-4x5.mp4")
            run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{t0 + 0.4}",
                    "-i",
                    str(vid),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"crop={W}:{W}:0:{BAND},scale=165:165",
                    str(f),
                ]
            )
            t = Image.open(f)
        grid.paste(t, (x + 38, y))
        gd.text((x + 38, y + 3), f" {day} ", font=font(20, BOLD), fill=GOLD)
    pages = [slides[0], save(grid, "highlights_grid"), *slides[1:]]
    for k, p in enumerate(pages, 1):
        Image.open(p).save(sd / f"slide{k:02d}.png")
    Image.open(pages[0]).convert("RGB").save(
        sd / "slides.pdf",
        save_all=True,
        append_images=[Image.open(p).convert("RGB") for p in pages[1:]],
    )
    # a contact sheet of every card (for review)
    th = [Image.open(p).resize((270, 338)) for p in pages]
    sheet = Image.new("RGB", (6 * 276, ((len(th) + 5) // 6) * 344), (40, 40, 40))
    for k, t in enumerate(th):
        sheet.paste(t, ((k % 6) * 276, (k // 6) * 344))
    sheet.save(HERE / "results" / "sheet.png")
    # the curiosity candidates, side by side (for choosing)
    cards = [Image.open(p).resize((324, 405)) for p in cur_cards.values()]
    cs = Image.new("RGB", (4 * 330, ((len(cards) + 3) // 4) * 450), (40, 40, 40))
    cd = ImageDraw.Draw(cs)
    for k, (key, t) in enumerate(zip(cur_cards, cards)):
        x, y = (k % 4) * 330, (k // 4) * 450
        cs.paste(t, (x, y))
        tag = f"in draft {DRAFT}" if key in IN_VIDEO else ""
        cd.text(
            (x + 6, y + 412),
            f"{key}  {tag}",
            font=font(20, BOLD),
            fill=GOLD if tag else MUTED,
        )
    cs.save(HERE / "results" / "curiosities_sheet.png")
    print("wrote", video, len(pages), "slides")


if __name__ == "__main__":
    main()

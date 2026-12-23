"""Door 24, Part V: the numbers behind the calendar, recomputed on demand.

Writes results/stats.json (read by make_24.py). Re-run just before 24 Dec.

- Claude: every assistant message's usage in the Claude Code session logs of
  this project (main sessions and their subagents), each API response counted
  once by message id. Output tokens; total input = input + cache writes +
  cache reads (cache reads = the conversation read again at each step).
- Novels: the output tokens as text, at about 1.3 tokens per English word and
  about 100,000 words per novel, rounded to the nearest 5.
- Human effort: the human's own typed messages in the main sessions (prompts,
  including those queued while Claude was working; not task notifications,
  agent reports, tool results or system text), and the days they fall on
  (Europe/Oslo). Counts only; no message content is stored.
- Code: lines in the files tracked by git under doors/, render/, overview/
  and tests/ with the extensions .py, .sh, .jl, .yml, .yaml, .lean (patches,
  data, generated media and third-party code are not tracked there).
- eX3: Slurm accounting for the calendar's jobs since 14 Nov (job names
  xmas-* and endfoot-*), core-hours = CPU-hours / 2 (two hardware threads
  per core). Falls back to the project's own compute record if eX3 is not
  reachable.
- Workstation core-hours and rendering hours: estimates from the project's own
  compute record.
- Energy, about: from those hours, with the assumptions below; shown on the
  compute card and the energy card, so the two always agree.

Usage: python stats_24.py [--no-ex3]
"""

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = Path.home() / ".claude/projects" / ("-" + str(ROOT).strip("/").replace("/", "-"))
OSLO = ZoneInfo("Europe/Oslo")
CODE_DIRS = ("doors", "render", "overview", "tests")
CODE_EXT = (".py", ".sh", ".jl", ".yml", ".yaml", ".lean")
# Energy, about: watts per busy core
# from the CPUs' TDP per core (low, high), plus 30-60 % for memory, board and
# fans, times the data centre's overhead (PUE 1.3-1.5) on eX3; the workstation
# (a laptop) at 4-8 W per busy simulation core and 25-45 W while rendering.
# Claude's own inference energy is not public and is left out.
EX3_W_PER_CORE = {
    "epyc7601": (180 / 32, 180 / 32),  # n001-n004: 2 x AMD EPYC 7601, 32 cores
    "milan": (225 / 64, 280 / 64),  # n015-n016: 2 x 64-core EPYC Milan
}
EX3_NODES = {"n001": "epyc7601", "n002": "epyc7601", "n003": "epyc7601"}
EX3_NODES |= {"n004": "epyc7601", "n015": "milan", "n016": "milan"}
NODE_EXTRA, PUE = (1.3, 1.6), (1.3, 1.5)
# Claude's output as novels: tokens per English word, words per novel
TOKENS_PER_WORD, WORDS_PER_NOVEL = 1.3, 100_000
WS_W_PER_CORE, WS_W_RENDER = (4, 8), (25, 45)


def tokens():
    mains = sorted(LOGS.glob("*.jsonl"))
    subs = sorted(LOGS.glob("*/subagents/agent-*.jsonl"))
    usage = {}
    for f in [*mains, *subs]:
        with open(f) as fh:
            for line in fh:
                if '"usage"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("type") != "assistant":
                    continue
                m = r.get("message") or {}
                u = m.get("usage")
                if not u or not m.get("id"):
                    continue
                usage[m["id"]] = u  # the last record of a response holds its usage
    out = sum(u.get("output_tokens", 0) for u in usage.values())
    read = sum(u.get("cache_read_input_tokens", 0) for u in usage.values())
    total_in = read + sum(
        u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
        for u in usage.values()
    )
    novels = out / TOKENS_PER_WORD / WORDS_PER_NOVEL
    return {
        "novels": 5 * int(novels / 5 + 0.5),  # to the nearest 5
        "sessions": len(mains),
        "subagents": len(subs),
        "responses": len(usage),
        "output_tokens": out,
        "input_tokens": total_in,
        "cache_read_share": read / total_in if total_in else 0.0,
    }


def _own_text(text):
    t = text.strip()
    return bool(t) and not t.startswith(
        (
            "<",
            "[Request interrupted",
            "Another Claude session",
            "This session is being continued",
        )
    )


def human():
    when = []
    for f in sorted(LOGS.glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                if '"type":"user"' not in line and '"queued_command"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ts = r.get("timestamp")
                if not ts:
                    continue
                if r.get("type") == "user" and not (
                    r.get("isMeta") or r.get("isCompactSummary")
                ):
                    c = (r.get("message") or {}).get("content")
                    if isinstance(c, list):
                        if any(
                            isinstance(b, dict) and b.get("type") == "tool_result"
                            for b in c
                        ):
                            continue
                        c = " ".join(
                            b.get("text", "") for b in c if isinstance(b, dict)
                        )
                    if isinstance(c, str) and _own_text(c):
                        when.append(ts)
                elif r.get("type") == "attachment":
                    a = r.get("attachment") or {}
                    if a.get("type") == "queued_command" and _own_text(
                        str(a.get("prompt", ""))
                    ):
                        when.append(ts)
    days = Counter(
        datetime.fromisoformat(t).astimezone(OSLO).date().isoformat() for t in when
    )
    return {
        "messages": len(when),
        "days": len(days),
        "first_day": min(days) if days else None,
        "last_day": max(days) if days else None,
    }


def code():
    files = subprocess.run(
        ["git", "ls-files", *CODE_DIRS],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    files = [f for f in files if f.endswith(CODE_EXT)]
    lines = 0
    for f in files:
        try:
            with open(ROOT / f, errors="ignore") as fh:
                lines += sum(1 for _ in fh)
        except OSError:
            pass
    return {"files": len(files), "lines": lines}


def compute_md():
    s = (HERE / "compute.md").read_text()
    num = lambda pat: float(re.search(pat, s).group(1).replace(",", ""))
    return {
        "ex3_core_hours": num(r"\*\*eX3:\*\* ([\d,.]+) core-hours"),
        "ex3_jobs": int(num(r"core-hours so far over (\d+) jobs")),
        "workstation_core_hours": num(
            r"\*\*Workstation simulations:\*\* about ([\d,.]+) core-hours"
        ),
        "render_hours": num(
            r"\*\*Rendering on the workstation:\*\* about ([\d,.]+) hours"
        ),
        "source": "compute.md",
    }


def ex3():
    cmd = (
        "export PATH=/cm/shared/apps/slurm/current/bin:$PATH; "
        "sacct -S 2026-11-14 -X -P -n -o JobName,CPUTimeRAW,State,NodeList"
    )
    r = subprocess.run(
        ["timeout", "60", "ssh", "-o", "BatchMode=yes", "ex3", cmd],
        check=False,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200])
    jobs, cpu, running, by_node = 0, 0.0, 0, Counter()
    for row in r.stdout.splitlines():
        name, raw, state, nodes = (row.split("|") + ["", "", "", ""])[:4]
        if not name.startswith(("xmas-", "endfoot-")):
            continue
        jobs += 1
        cpu += float(raw or 0)
        running += state.startswith("RUNNING")
        by_node[EX3_NODES.get(nodes, "other")] += float(raw or 0) / 3600 / 2
    return {
        "ex3_jobs": jobs,
        "ex3_core_hours": cpu / 3600 / 2,
        "ex3_running": running,
        "ex3_core_hours_by_node": dict(by_node),
    }


def energy(stats):
    """About how many kWh the calendar's computing used (low, high, about)."""
    # core-hours on a node type not known (or eX3 not reachable): the mean of
    # the two node types (the calendar's eX3 hours split about evenly)
    mean = tuple(sum(w[i] for w in EX3_W_PER_CORE.values()) / 2 for i in (0, 1))
    by = stats.get("ex3_core_hours_by_node") or {"other": stats["ex3_core_hours"]}
    lo = hi = 0.0
    for kind, ch in by.items():
        w = EX3_W_PER_CORE.get(kind, mean)
        lo += ch * w[0] * NODE_EXTRA[0] * PUE[0] / 1000
        hi += ch * w[1] * NODE_EXTRA[1] * PUE[1] / 1000
    ws, rh = stats["workstation_core_hours"], stats["render_hours"]
    lo += (ws * WS_W_PER_CORE[0] + rh * WS_W_RENDER[0]) / 1000
    hi += (ws * WS_W_PER_CORE[1] + rh * WS_W_RENDER[1]) / 1000
    return {"low": lo, "high": hi, "about": round((lo + hi) / 2)}


def main():
    md = compute_md()
    stats = {"as_of": datetime.now(OSLO).strftime("%-d %b %Y"), **md}
    if "--no-ex3" not in sys.argv:
        try:
            stats.update(ex3(), source="sacct + compute.md")
        except Exception as e:  # noqa: BLE001  (eX3 unreachable: keep compute.md)
            stats["ex3_error"] = str(e)
    stats["energy_kwh"] = energy(stats)
    stats["claude"] = tokens()
    stats["human"] = human()
    stats["code"] = code()
    out = HERE / "results" / "stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

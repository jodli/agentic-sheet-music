"""Song structure linter: checks a section file (.json) against the recording.

First cut of the rule set for the song map. Same output and exit code as the other linters.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import Issue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import song_map as sm  # noqa: E402

KINDS = {"hook", "verse", "chorus", "bridge"}
STRONG_REPEAT = 5.0  # sigma


def lint_plan(plan: dict) -> list[Issue]:
    """Rules that need no audio."""
    issues: list[Issue] = []
    names: list[str] = []
    last = -1.0
    for s in plan["sections"]:
        name = s["name"]
        if name in names:
            issues.append(Issue("ERROR", "duplicate-section", name, "Section name is used twice"))
        start = sm.parse_clock(s["start"])
        if start <= last:
            issues.append(Issue("ERROR", "section-order", name, f"Starts at {s['start']}, before the previous section"))
        if s["kind"] not in KINDS:
            issues.append(Issue("ERROR", "section-kind", name, f"Unknown kind '{s['kind']}', use one of {sorted(KINDS)}"))
        if "same_as" in s and s["same_as"] not in names:
            issues.append(Issue("ERROR", "unknown-reference", name, f"same_as '{s['same_as']}' is not an earlier section"))
        if "chart" in s:
            try:
                sm.parse_chart(s["chart"])
            except ValueError as err:
                issues.append(Issue("ERROR", "chart-syntax", name, str(err)))
        names.append(name)
        last = start
    return issues


def lint_song(song: sm.Song, evidence: dict) -> list[Issue]:
    issues: list[Issue] = []
    if song.grid.agreement < 0.7:
        issues.append(Issue("ERROR", "beat-unclear", "song",
                            f"Only {song.grid.agreement:.0%} of windows agree on the beat, bars can't be trusted"))

    full, _, _ = sm.beat_features(song.notes)
    sections = evidence["sections"]
    for s in sections:
        loc = f"{s['name']} {s['time'].split('-')[0]}"
        if c := s.get("check"):
            if not c["holds"]:
                issues.append(Issue("ERROR", "repeat-claim", loc,
                                    f"Claims to repeat {s['same_as']} (+{s.get('semitones', 0)}), audio says {c['best_fit']}, "
                                    f"+{c['semitones']}, {c['similarity']} against chance {c['chance_level']}"))
        if not s["bar_line_found_unaided"]:
            issues.append(Issue("WARN", "section-off-bar", loc, "Starts where the audio alone shows no bar line"))
        if "chart" in s and len(sm.parse_chart(s["chart"])) != s["bars"]:
            issues.append(Issue("ERROR", "chart-length", loc,
                                f"Chart has {len(sm.parse_chart(s['chart']))} bars, the recording {s['bars']}"))
        if "center" in s:
            top = [k for _, k in sm.rank_keys(full[:, s["start_beat"]: s["end_beat"]])[:5]]
            if s["center"] not in top:
                issues.append(Issue("WARN", "key-claim", loc, f"Claims {s['center']}, the notes suggest {', '.join(top[:3])}"))

    for c in evidence["passages"]:
        if not c["holds"]:
            issues.append(Issue("ERROR", "passage-claim", c["at"],
                                f"'{c['name']}' scores {c['similarity']}, chance is {c['chance_level']}"))
    for mo in evidence["motifs"]:
        for h in mo["claimed"]:
            if h["better_than"] < 0.95:
                issues.append(Issue("WARN", "motif-claim", h["time"],
                                    f"'{mo['name']}' is no better here than at {1 - h['better_than']:.0%} of all spots"))

    for c in evidence["chart"]:
        if c["rank"] > 2 and not c["unsure"]:
            issues.append(Issue("WARN", "chord-claim", f"{c['section']} bar {c['bar_in_section']}.{c['half'] * 2 - 1} {c['time']}",
                                f"{c['chord']} fits the notes only {c['rank']}. best of its 12 positions"))

    for c in evidence["chart_shift"]:
        if c["gain"] > 0.02:
            issues.append(Issue("ERROR", "chart-shift", c["section"],
                                f"The chart fits better {c['best_shift']:+d} beat(s) away, the bar lines are probably off"))

    meters = [r["beats"] for r in evidence["bars"]]
    usual = max(set(meters), key=meters.count)
    odd = [f"{r['time']} ({r['beats']}/4)" for r in evidence["bars"][:-1] if r["beats"] != usual]
    if odd:
        issues.append(Issue("WARN", "odd-bar", f"{len(odd)} bars", f"Not {usual}/4, check by ear: {', '.join(odd)}"))

    # Strong repeats nobody mentioned are the most likely thing an agent has missed
    def section_at(beat: float) -> dict | None:
        return next((s for s in sections if s["start_beat"] <= beat < s["end_beat"]), None)

    root = {s["name"]: s.get("same_as", s["name"]) for s in sections}
    linked = [(sm.to_beat(song, c["from"]), sm.to_beat(song, c["at"]), c["beats"]) for c in evidence["passages"]]
    for rep in evidence["repeats"]:
        mid = rep["beats"] / 2
        a, b = section_at(rep["from"] + mid), section_at(rep["to"] + mid)
        if rep["sigmas"] < STRONG_REPEAT or not a or not b or root[a["name"]] == root[b["name"]] or a["kind"] == b["kind"]:
            continue
        lag = rep["to"] - rep["from"]
        if any(q - p == lag and p < rep["from"] + rep["beats"] and p + n > rep["from"] for p, q, n in linked):
            continue
        issues.append(Issue("WARN", "unlinked-repeat", f"{rep['from_time']} -> {rep['to_time']}",
                            f"{rep['beats']} beats return at +{rep['semitones']} semitones ({a['name']} -> {b['name']}), "
                            "the section file does not mention it"))
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Song Structure Linter")
    parser.add_argument("sections", type=Path, help="Path to the section file (.json)")
    parser.add_argument("audio", type=Path, help="Path to the recording")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print the full song map")
    args = parser.parse_args()

    plan = json.loads(args.sections.read_text(encoding="utf-8"))
    issues = lint_plan(plan)
    print(f"=== Song Structure Lint: {args.sections.name} ===")
    if not any(i.severity == "ERROR" for i in issues):
        try:
            song, evidence = sm.build_map(args.audio, plan)
        except ValueError as err:
            issues.append(Issue("ERROR", "off-beat-time", args.sections.name, str(err)))
        else:
            print(f"{song.grid.bpm:.2f} BPM | {len(evidence['bars'])} bars | "
                  + " ".join(s["name"].replace(" ", "") for s in evidence["sections"]))
            if evidence["chart"]:
                first = sum(c["rank"] == 1 for c in evidence["chart"])
                print(f"Chart: {first} of {len(evidence['chart'])} chords are the best fit, "
                      f"{sum(c['unsure'] for c in evidence['chart'])} marked unsure")
            if args.verbose:
                print("\n" + sm.report(song, evidence))
            issues.extend(lint_song(song, evidence))

    errors = [i for i in issues if i.severity == "ERROR"]
    warns = [i for i in issues if i.severity == "WARN"]
    if issues:
        print()
        for i in issues:
            print(f"[{i.severity}] {i.rule} ({i.location}): {i.message}")
    else:
        print("\nPASS: 0 errors, 0 warnings")
    print(f"\nSummary: {len(errors)} error(s), {len(warns)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

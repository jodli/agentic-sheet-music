"""Barbershop (TTBB) music theory linter powered by LilyPond + music21.

Usage:
    uv run python linter/barbershop_lint.py scores/aura-lee.ly
"""

from __future__ import annotations

import sys
from pathlib import Path

from music21 import chord, converter, harmony, pitch

_LINTER_DIR = str(Path(__file__).resolve().parent)
if _LINTER_DIR not in sys.path:
    sys.path.insert(0, _LINTER_DIR)

from common import (  # noqa: E402
    Issue,
    build_key_map,
    build_measure_map,
    build_vertical_slices,
    check_doubled_leading_tone,
    check_empty_parts,
    check_final_cadence_root,
    compile_lilypond,
    extract_voice_events,
    format_loc,
)

# BHS TTBB concert pitch ranges (MIDI note numbers)
VOICE_RANGES: dict[str, tuple[str, str]] = {
    "Tenor": ("E3", "E5"),
    "Lead": ("C3", "D5"),
    "Baritone": ("A2", "Eb4"),
    "Bass": ("F2", "Eb4"),
}

PART_ORDER = ["Tenor", "Lead", "Baritone", "Bass"]

# Pitch-class sets (relative to root 0) considered barbershop dominant chords
DOM7_SETS = {
    frozenset({0, 4, 7, 10}),  # full dominant 7th
    frozenset({0, 4, 10}),     # dominant 7th (no 5th)
    frozenset({0, 2, 4, 10}),  # dominant 9th (no 5th)
    frozenset({0, 2, 4, 7, 10}),
}


def is_barbershop_dom7(pitches: list[pitch.Pitch]) -> bool:
    pcs = {p.pitchClass for p in pitches}
    for root_pc in pcs:
        normalized = frozenset((pc - root_pc) % 12 for pc in pcs)
        if normalized in DOM7_SETS:
            return True
    return False


def lint_midi(midi_path: Path) -> tuple[list[Issue], dict[str, object]]:
    score = converter.parse(str(midi_path))
    parts = list(score.parts)
    issues = check_empty_parts(midi_path)

    if len(parts) != 4:
        issues.append(
            Issue("ERROR", "part-count", midi_path.name, f"Expected 4 TTBB parts, found {len(parts)}")
        )
        return issues, {}

    part_map: dict[str, object] = {}
    for idx, part in enumerate(parts):
        name = part.partName or PART_ORDER[idx]
        matched = next((p for p in PART_ORDER if p.lower() in name.lower()), PART_ORDER[idx])
        part_map[matched] = part

    measures = build_measure_map(score)
    key_map = build_key_map(score)
    voice_events, all_boundaries = extract_voice_events(part_map, PART_ORDER)
    slice_records = build_vertical_slices(voice_events, all_boundaries, PART_ORDER)

    # 1. Range, melody span, and melodic leap checks
    for voice_name in PART_ORDER:
        events = voice_events[voice_name]
        if not events:
            issues.append(Issue("ERROR", "empty-part", voice_name, "Part has no notes"))
            continue

        lo_str, hi_str = VOICE_RANGES[voice_name]
        lo_midi = pitch.Pitch(lo_str).midi
        hi_midi = pitch.Pitch(hi_str).midi

        for start, _end, _dur, p, _vel in events:
            loc = f"{voice_name} {format_loc(start, measures)}"
            if p.midi < lo_midi or p.midi > hi_midi:
                issues.append(
                    Issue(
                        "ERROR",
                        "voice-range",
                        loc,
                        f"{p.nameWithOctave} outside {voice_name} range ({lo_str}-{hi_str})",
                    )
                )

        if voice_name == "Lead":
            min_p = min((e[3] for e in events), key=lambda p: p.midi)
            max_p = max((e[3] for e in events), key=lambda p: p.midi)
            span = max_p.midi - min_p.midi
            if span > 16:
                issues.append(
                    Issue(
                        "WARN",
                        "melody-span",
                        "Lead",
                        f"Melody spans {span} semitones ({min_p.nameWithOctave}-{max_p.nameWithOctave}); BHS recommends <= 16 (a 10th)",
                    )
                )

        for (_s1, _e1, _d1, p1, _v1), (s2, _e2, _d2, p2, _v2) in zip(events, events[1:]):
            leap = abs(p2.midi - p1.midi)
            loc = f"{voice_name} {format_loc(s2, measures)}"
            if leap > 12:
                issues.append(
                    Issue(
                        "WARN",
                        "melodic-leap",
                        loc,
                        f"Large leap of {leap} semitones ({p1.nameWithOctave} -> {p2.nameWithOctave})",
                    )
                )
            elif leap == 6 and voice_name in {"Tenor", "Baritone"}:
                issues.append(
                    Issue(
                        "WARN",
                        "tritone-leap",
                        loc,
                        f"Tritone leap ({p1.nameWithOctave} -> {p2.nameWithOctave})",
                    )
                )

    # 2. Shared checks (final cadence root, doubled leading tone)
    issues.extend(check_doubled_leading_tone(slice_records, key_map, measures, min_voices=4))
    issues.extend(check_final_cadence_root(slice_records, "Bass", min_voices=4))

    # 3. Vertical slice analysis (BHS voicing, close spacing, minor-2nd clashes, dom7 ratio)
    total_chords = 0
    dom7_chords = 0
    bari_crossings = 0
    chord_timeline: list[tuple[str, str, list[str]]] = []

    for start, _end, meta in slice_records:
        if len(meta) < 4:
            continue

        total_chords += 1
        loc = format_loc(start, measures)
        active = {v: m[2] for v, m in meta.items()}

        t_p, l_p, br_p, bs_p = active["Tenor"], active["Lead"], active["Baritone"], active["Bass"]

        if t_p.midi < l_p.midi:
            issues.append(
                Issue(
                    "ERROR",
                    "tenor-above-lead",
                    loc,
                    f"Tenor ({t_p.nameWithOctave}) dropped below Lead ({l_p.nameWithOctave})",
                )
            )
        if bs_p.midi > br_p.midi or bs_p.midi > l_p.midi:
            issues.append(
                Issue(
                    "ERROR",
                    "bass-lowest",
                    loc,
                    f"Bass ({bs_p.nameWithOctave}) is not the lowest voice",
                )
            )
        if br_p.midi > t_p.midi:
            issues.append(
                Issue(
                    "WARN",
                    "baritone-below-tenor",
                    loc,
                    f"Baritone ({br_p.nameWithOctave}) crossed above Tenor ({t_p.nameWithOctave})",
                )
            )
        if br_p.midi > l_p.midi:
            bari_crossings += 1

        upper_midis = [t_p.midi, l_p.midi, br_p.midi]
        upper_span = max(upper_midis) - min(upper_midis)
        if upper_span > 16:
            issues.append(
                Issue(
                    "WARN",
                    "close-spacing",
                    loc,
                    f"Upper 3 voices span {upper_span} semitones (> 16 / minor 10th)",
                )
            )

        sorted_pitches = sorted(active.values(), key=lambda p: p.midi)
        for low_p, high_p in zip(sorted_pitches, sorted_pitches[1:]):
            if high_p.midi - low_p.midi == 1:
                issues.append(
                    Issue(
                        "ERROR",
                        "minor-second-clash",
                        loc,
                        f"Minor 2nd clash between {low_p.nameWithOctave} and {high_p.nameWithOctave}",
                    )
                )

        ch = chord.Chord(sorted_pitches)
        if is_barbershop_dom7(sorted_pitches):
            dom7_chords += 1

        try:
            symbol = harmony.chordSymbolFigureFromChord(ch)
        except Exception:
            symbol = ch.pitchedCommonName
        chord_timeline.append(
            (loc, symbol, [bs_p.nameWithOctave, br_p.nameWithOctave, l_p.nameWithOctave, t_p.nameWithOctave])
        )

    dom7_ratio = (dom7_chords / total_chords) if total_chords else 0.0
    if total_chords > 0 and dom7_ratio < 0.33:
        issues.append(
            Issue(
                "WARN",
                "dom7-ratio",
                "Score",
                f"Dominant 7th/9th ratio is {dom7_ratio:.0%} ({dom7_chords}/{total_chords}); BHS target is >= 33%",
            )
        )

    stats = {
        "total_chords": total_chords,
        "dom7_chords": dom7_chords,
        "dom7_ratio": dom7_ratio,
        "bari_crossings": bari_crossings,
        "timeline": chord_timeline,
    }
    return issues, stats


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    verbose = "-v" in sys.argv[1:] or "--verbose" in sys.argv[1:]
    if not args:
        print("Usage: barbershop_lint.py [-v|--verbose] <score.ly|score.midi>")
        return 2

    target = Path(args[0]).resolve()
    all_issues: list[Issue] = []

    if target.suffix == ".ly":
        out_dir = target.parent.parent / "build"
        midi_path, compile_issues = compile_lilypond(target, out_dir)
        all_issues.extend(compile_issues)
        if not midi_path.exists():
            for issue in all_issues:
                print(f"[{issue.severity}] {issue.rule} ({issue.location}): {issue.message}")
            return 1
    else:
        midi_path = target

    lint_issues, stats = lint_midi(midi_path)
    all_issues.extend(lint_issues)

    print(f"=== Barbershop Lint: {target.name} ===")
    if stats:
        print(
            f"Chords: {stats['total_chords']} | "
            f"Barbershop 7th/9th: {stats['dom7_chords']} ({stats['dom7_ratio']:.0%}) | "
            f"Bari-over-Lead crossings: {stats['bari_crossings']}"
        )
        if verbose:
            print("\nChord timeline (Bass / Bari / Lead / Tenor):")
            for loc, sym, voices in stats["timeline"]:
                print(f"  {loc:10s} | {sym:18s} | {' '.join(voices)}")

    errors = [i for i in all_issues if i.severity == "ERROR"]
    warns = [i for i in all_issues if i.severity == "WARN"]

    if all_issues:
        print()
        for i in all_issues:
            print(f"[{i.severity}] {i.rule} ({i.location}): {i.message}")
    else:
        print("\nPASS: 0 errors, 0 warnings")

    print(f"\nSummary: {len(errors)} error(s), {len(warns)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

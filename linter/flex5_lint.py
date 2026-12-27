"""Flex 5 Brass Quintet music theory and playability linter (LilyPond + music21).

Built for the quintet (Trumpet 1, Trumpet 2, Horn, Trombone, Tuba) and also takes bigger
brass groups: up to Trumpet 1-3, Horn 1-2, Trombone 1-2 and Tuba (e.g. a sextet with three
trumpets). Roles come from the part names (see guess_role), or from --roles.

Usage:
    uv run python linter/flex5_lint.py scores/flex-song-quintet.ly
    uv run python linter/flex5_lint.py -v --flex-safe --reference scores/flex-song.ly scores/flex-song-quintet.ly
    uv run python linter/flex5_lint.py --roles "Trumpet 1,Trumpet 2,Trumpet 3,Horn,Trombone,Tuba" sextet.mid
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from music21 import chord, converter, harmony, key, pitch, tempo

_LINTER_DIR = str(Path(__file__).resolve().parent)
if _LINTER_DIR not in sys.path:
    sys.path.insert(0, _LINTER_DIR)

from tune_detect import stretches_to_spec, suggest_tune  # noqa: E402
from energy import energy_rows, format_energy, midi_programs  # noqa: E402
from common import (  # noqa: E402
    Issue,
    build_measure_map,
    build_vertical_slices,
    check_chord_completeness,
    check_final_cadence_root,
    check_low_interval_limits,
    check_melody_fidelity_and_handoffs,
    check_parallel_5ths_8ves,
    check_tendency_resolution,
    check_upper_spacing_holes,
    compile_lilypond,
    bar_at,
    build_key_map,
    extract_voice_events,
    find_doubled_lines,
    format_key_map,
    format_loc,
    KeySpan,
)

# The default quintet; five unnamed parts take these roles in score order.
PART_ORDER = ["Trumpet 1", "Trumpet 2", "Horn", "Trombone", "Tuba"]

# Every role the linter knows, top to bottom. A score uses any of them, each at most once.
ROLE_ORDER = ["Trumpet 1", "Trumpet 2", "Trumpet 3", "Horn", "Horn 2", "Trombone", "Trombone 2", "Tuba"]
ROLE_FAMILY = {
    "Trumpet 1": "trumpet", "Trumpet 2": "trumpet", "Trumpet 3": "trumpet",
    "Horn": "horn", "Horn 2": "horn",
    "Trombone": "trombone", "Trombone 2": "trombone",
    "Tuba": "tuba",
}
SHORT_NAME = {
    "Trumpet 1": "Tpt 1", "Trumpet 2": "Tpt 2", "Trumpet 3": "Tpt 3",
    "Horn": "Horn", "Horn 2": "Horn 2",
    "Trombone": "Tbn", "Trombone 2": "Tbn 2",
    "Tuba": "Tuba",
}
# Roles beyond the quintet take their range limits from the role named here, so a profile
# that overrides "Horn" covers "Horn 2" as well.
INHERITS = {"Trumpet 3": "Trumpet 2", "Horn 2": "Horn", "Trombone 2": "Trombone"}

# Practical concert-pitch ranges for community / wind-band brass quintet
VOICE_RANGES: dict[str, tuple[str, str]] = {
    "Trumpet 1": ("F3", "F5"),
    "Trumpet 2": ("F3", "D5"),
    "Horn": ("F2", "Bb4"),
    "Trombone": ("E2", "F4"),
    "Tuba": ("E1", "C4"),
}

# Extended / advanced concert-pitch ceilings (WARN between practical and extended, ERROR above)
EXTENDED_HIGH: dict[str, str] = {
    "Trumpet 1": "G5",  # written A5 for Bb trumpet
    "Trombone": "Bb4",
}

# True Flex 5 substitution-safe concert-pitch ranges (brass + woodwind + string swap safe)
FLEX_SAFE_RANGES: dict[str, tuple[str, str]] = {
    "Trumpet 1": ("Bb3", "F5"),
    "Trumpet 2": ("G3", "C5"),
    "Horn": ("C3", "G4"),
    "Trombone": ("Bb2", "D4"),
    "Tuba": ("C2", "Bb3"),
}

# Classic Bb tenor trombone slide-position traps (concert MIDI pitch)
TBN_POS_1_2 = {
    34, 41, 46, 50, 53, 56, 58, 60, 62, 65,  # 1st pos partials
    33, 40, 45, 49, 52, 55, 57, 59, 61, 64,  # 2nd pos partials (excl. E2 which is 7th)
} - {40, 41}
TBN_POS_6_7 = {40, 41, 47, 48}  # E2 (7th), F2 (6th), B2 (7th), C3 (6th)


def check_brass_keys(key_map: list[KeySpan], measures, where: str) -> list[Issue]:
    """Every key of the piece with more than one sharp: flat keys (Bb, Eb, F, Ab) suit brass better.

    One finding per key span; where names the score when the piece has only one key."""
    issues: list[Issue] = []
    for span in key_map:
        sharps = span.sharps
        if sharps is None:  # key found from the notes: "Bb major" -> music21 "B-"
            tonic = span.name.split()[0]
            sharps = key.Key(tonic[0] + tonic[1:].replace("b", "-"), span.mode).sharps
        if sharps > 1:
            loc = where if len(key_map) == 1 else f"m.{bar_at(span.start, measures)}"
            issues.append(
                Issue(
                    "WARN",
                    "brass-friendly-key",
                    loc,
                    f"Concert key {span.name} has {sharps} sharps; flat keys (Bb, Eb, F, Ab) suit brass better",
                )
            )
    return issues


def role_limit(table: dict, role: str):
    """A role's entry in VOICE_RANGES / EXTENDED_HIGH / FLEX_SAFE_RANGES, inherited if it has none."""
    return table.get(role) or table.get(INHERITS.get(role, ""))


# Checked in this order: "Flügelhorn" is a trumpet, "Bass trombone" a trombone.
FAMILY_WORDS = [
    ("trumpet", ("trumpet", "trompete", "tpt", "cornet", "kornett", "flugel", "flügel")),
    ("trombone", ("trombone", "posaune", "tbn")),
    ("horn", ("horn", "baritone", "bariton", "euphonium", "hn")),
    ("tuba", ("tuba", "bass", "tba")),
]
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "i": 1, "ii": 2, "iii": 3}


def guess_role(name: str) -> tuple[str | None, int | None]:
    """(family, number) from a part name such as 'Trumpet 2', ':trumpetTwo', 'Posaune II', 'Baritone'.

    The number is None when the name has none."""
    low = name.lower()
    for family, words in FAMILY_WORDS:
        word = next((w for w in words if w in low), None)
        if word is None:
            continue
        rest = low.replace(word, " ", 1)
        found = re.search(r"\d+|one|two|three|\b(?:iii|ii|i)\b", rest)
        if not found:
            return family, None
        token = found.group(0)
        return family, int(token) if token.isdigit() else NUMBER_WORDS[token]
    return None, None


def role_name(family: str, number: int) -> str | None:
    if family == "tuba":
        return "Tuba"
    base = {"trumpet": "Trumpet", "horn": "Horn", "trombone": "Trombone"}[family]
    if family == "trumpet":
        role = f"{base} {number}"
    else:
        role = base if number == 1 else f"{base} {number}"
    return role if role in ROLE_ORDER else None


def assign_roles(names: list[str], explicit: list[str] | None = None) -> tuple[list[str] | None, str]:
    """One role per part, in score order, or (None, reason).

    Numbered names are placed first; an unnumbered name takes the lowest free number of its
    family. Five parts whose names say nothing fall back to the quintet order by position."""
    if explicit:
        roles: list[str | None] = list(explicit)
        if len(roles) != len(names):
            return None, f"--roles gives {len(roles)} roles for {len(names)} parts"
        unknown = [r for r in roles if r not in ROLE_ORDER]
        if unknown:
            return None, f"Unknown role(s) {', '.join(unknown)}; known: {', '.join(ROLE_ORDER)}"
    else:
        guesses = [guess_role(n) for n in names]
        roles = [role_name(f, n) if f and n else None for f, n in guesses]
        used = {r for r in roles if r}
        for i, (family, number) in enumerate(guesses):
            if family and number is None:
                for n in (1, 2, 3):
                    candidate = role_name(family, n)
                    if candidate and candidate not in used:
                        roles[i] = candidate
                        used.add(candidate)
                        break
        if None in roles and len(names) == len(PART_ORDER):
            roles = [r or PART_ORDER[i] for i, r in enumerate(roles)]
        if None in roles:
            unclear = [names[i] or f"part {i + 1}" for i, r in enumerate(roles) if r is None]
            return None, (
                f"Cannot tell the role of {', '.join(unclear)} from the part name; "
                f"name the parts or pass --roles (known: {', '.join(ROLE_ORDER)})"
            )
    doubled = sorted({r for r in roles if roles.count(r) > 1})
    if doubled:
        return None, (
            f"Role(s) {', '.join(doubled)} given to more than one part "
            f"(part names: {', '.join(names)}); pass --roles"
        )
    return roles, ""


TUNE_SPEC_HELP = (
    'where the tune is, when there is no reference: one part for the whole piece ("Trumpet 1", or "1" '
    'for the top part) or bar ranges per part ("Horn:5-17, Trumpet 2:18-20, none:78-83")'
)


def resolve_part(token: str, order: list[str]) -> str | None:
    """A part named by the user: role ('Trombone'), short name ('Tpt 1'), instrument word
    ('Baritone') or position from the top ('1')."""
    low = token.strip().lower()
    if low.isdigit():
        n = int(low)
        return order[n - 1] if 1 <= n <= len(order) else None
    for role in order:
        if low in (role.lower(), SHORT_NAME[role].lower()):
            return role
    fam, num = guess_role(low)
    if fam is None:
        return None
    candidates = [r for r in order if ROLE_FAMILY[r] == fam]
    if num is None:
        return candidates[0] if len(candidates) == 1 else None
    role = role_name(fam, num)
    return role if role in order else None


def tune_segments_from_spec(spec: str, order: list[str], measures, voice_events):
    """Melody segments (part, start, end, note count) from what the user said about the tune.

    Returns (segments, problem); problem is None when the whole spec was understood."""
    if not measures:
        return [], "score has no bars"
    bar_span = {num: (s, e) for s, e, num in measures}
    # the measure map runs past the last note; the score ends with the last bar that has a note
    piece_end = max((ev[1] for evs in voice_events.values() for ev in evs), default=measures[-1][1])
    first_bar, last_bar = measures[0][2], bar_at(piece_end - 1e-3, measures)
    segments = []
    for item in re.split(r"[,;]", spec):
        if not item.strip():
            continue
        part_tok, _, range_tok = item.partition(":")
        if part_tok.strip().lower() in ("none", "-"):
            continue  # stretch without a tune: simply no segment
        role = resolve_part(part_tok, order)
        if role is None:
            return [], f"unknown part '{part_tok.strip()}' (parts: {', '.join(order)}, or 1-{len(order)} from the top)"
        if range_tok.strip():
            m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", range_tok)
            if not m:
                return [], f"bar range '{range_tok.strip()}' not understood (use e.g. 5-17)"
            a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        else:
            a, b = first_bar, last_bar
        if a not in bar_span or b not in bar_span or b < a or b > last_bar:
            return [], f"bars {a}-{b} outside the score (bars {first_bar}-{last_bar})"
        seg_s, seg_e = bar_span[a][0], bar_span[b][1]
        count = sum(1 for ev in voice_events.get(role, []) if seg_s <= ev[0] < seg_e)
        segments.append((role, seg_s, seg_e, count))
    segments.sort(key=lambda seg: seg[1])
    return segments, None


def ask_for_tune(suggestion: str | None, stdout=sys.stdout) -> tuple[str | None, str | None]:
    """Ask in a terminal where the tune is, offering the tune detected from the notes. Returns
    (reference path, tune spec); both None to go on without the tune rules. Only called when
    someone is at the keyboard."""
    lines = [
        "",
        "The linter does not know where the tune is. Some rules need it (melody-buried, "
        "rhythmic-variety, rhythmic-independence, spacing-hole).",
    ]
    if suggestion:
        lines += [
            "Detected from the notes (right in about 80-95% of bars in tests, so please check):",
            f"  {suggestion}",
            "  1) use the detected tune",
            "  2) type where the tune is instead: one part (Trumpet 1, or 1 for the top part) or bar",
            "     ranges per part (Horn:5-17, Trumpet 2:18-20); to correct the detected list, copy and edit it",
        ]
    else:
        lines += [
            "  (nothing detected)",
            "  2) type where the tune is: one part (Trumpet 1, or 1 for the top part) or bar ranges "
            "per part (Horn:5-17, Trumpet 2:18-20)",
        ]
    lines += ["  3) use a reference file with the tune (.mid or .ly)", "  Enter) go on without the tune rules"]
    print("\n".join(lines), file=stdout)
    choice = input("Choice: ").strip()
    if choice == "1" and suggestion:
        return None, suggestion
    if choice == "2":
        spec = input("Where is the tune? ").strip()
        return None, spec or None
    if choice == "3":
        path = input("Reference file: ").strip().strip('"')
        return path or None, None
    return None, None


# Bass drops: thresholds for "the rest of the band thins out too" (stripped) versus "plays on"
DROP_FEWER_NOTES = 0.75   # accompaniment notes per beat at most 75% of the 2 bars before
DROP_FEWER_PARTS = 0.75   # or on average 3/4 of a part fewer playing
DROP_SOFTER = 8           # or about one dynamic level softer (MIDI velocity)


def find_bass_drops(voice_events, slice_records, measures, order, tune_at, bass="Tuba"):
    """Stretches where the bass rests while chords sound, each judged against the 2 bars before it.

    Returns (start, end, kind, runs): kind is "break" (1 bar or less), "stripped" or "plays on";
    runs lists the stretches where the band plays on: (start, end, before, during), each of before
    and during = (accompaniment notes per beat, accompaniment parts playing, mean velocity).
    The accompaniment is every part but the bass and the tune (all but the bass if the tune is unknown).
    A drop before the bass's first note (an intro without bass) is not judged."""
    spans = sorted((ev[0], ev[1]) for ev in voice_events.get(bass, []))
    if not spans or not measures:
        return []
    end_of_score = measures[-1][1]
    gaps, last = [], spans[0][1]
    for s, e in spans[1:]:
        if s - last > 1e-3:
            gaps.append((last, s))
        last = max(last, e)
    if end_of_score - last > 1e-3:
        gaps.append((last, end_of_score))

    def part_at(t):
        return tune_at(t) if tune_at else None

    def texture(a, b):
        """(accompaniment notes/beat, accompaniment parts playing, mean velocity, chord beats) in [a, b)."""
        length = b - a
        if length <= 1e-6:
            return None
        parts_time = chord_beats = 0.0
        for s, e, meta in slice_records:
            ov = min(b, e) - max(a, s)
            if ov <= 1e-6:
                continue
            tune = part_at(max(a, s))
            parts_time += ov * sum(1 for v in meta if v not in (bass, tune))
            if bass not in meta and len(meta) >= 3 and len({m[2].pitchClass for m in meta.values()}) >= 2:
                chord_beats += ov
        notes, vels = 0, []
        for v in order:
            if v == bass:
                continue
            for start, _end, _dur, _p, vel in voice_events[v]:
                if a - 1e-6 <= start < b - 1e-6:
                    vels.append(vel)
                    if v != part_at(start):
                        notes += 1
        mean_vel = sum(vels) / len(vels) if vels else 0.0
        return notes / length, parts_time / length, mean_vel, chord_beats

    def thinner(now, before):
        return (now[0] <= DROP_FEWER_NOTES * before[0] or now[1] <= before[1] - DROP_FEWER_PARTS
                or (before[2] - now[2] >= DROP_SOFTER and now[2] > 0))

    drops = []
    for a, b in gaps:
        during = texture(a, b)
        if not during or during[3] < 1.0 - 1e-6:
            continue  # nothing chordal sounds without the bass
        bar = next(((s, e) for s, e, _n in measures if s - 1e-6 <= a < e), measures[-1][:2])
        bar_len = bar[1] - bar[0]
        if b - a <= bar_len + 1e-3:
            drops.append((a, b, "break", []))
            continue
        before = texture(max(0.0, a - 2 * bar_len), a)
        runs, cur = [], None  # cur = [start, end, chord beats, [textures]]
        for s, e, _n in measures:
            lo, hi = max(a, s), min(b, e)
            if hi - lo <= 1e-6:
                continue
            now = texture(lo, hi)
            plays_on = now[3] >= 0.5 and not thinner(now, before)
            if plays_on and cur and abs(cur[1] - lo) <= 1e-3:
                cur[1], cur[2] = hi, cur[2] + now[3]
                cur[3].append((now, hi - lo))
            elif plays_on:
                if cur:
                    runs.append(cur)
                cur = [lo, hi, now[3], [(now, hi - lo)]]
            elif cur:
                runs.append(cur)
                cur = None
        if cur:
            runs.append(cur)
        warn = []
        for r_start, r_end, beats, parts in runs:
            if beats < bar_len - 1e-3:
                continue
            total = sum(w for _t, w in parts)
            avg = tuple(sum(t[i] * w for t, w in parts) / total for i in range(3))
            warn.append((r_start, r_end, before[:3], avg))
        drops.append((a, b, "plays on" if warn else "stripped", warn))
    return drops


def lint_midi(
    midi_path: Path,
    ref_midi_path: Path | None = None,
    ly_path: Path | None = None,
    flex_safe: bool = False,
    max_tutti: float = 0.75,
    roles: list[str] | None = None,
    tune_spec: str | None = None,
    sections: list[tuple[int, str]] | None = None,
) -> tuple[list[Issue], dict[str, object]]:
    score = converter.parse(str(midi_path))
    parts = list(score.parts)
    issues: list[Issue] = []

    names = [part.partName or "" for part in parts]
    assigned, problem = assign_roles(names, roles)
    if assigned is None:
        issues.append(Issue("ERROR", "part-roles", midi_path.name, problem))
        return issues, {}

    part_map: dict[str, object] = dict(zip(assigned, parts))
    order = [r for r in ROLE_ORDER if r in part_map]  # top to bottom
    family = ROLE_FAMILY
    upper_voices = [r for r in reversed(order) if r != "Tuba"]

    measures = build_measure_map(score)

    # Bar length (quarters) at offset t: rules count in real bars, so 6/8 and 3/4 count right
    def bar_len_at(t: float) -> float:
        return next((m_e - m_s for m_s, m_e, _n in measures if m_s - 1e-6 <= t < m_e), 4.0)

    # (offset, quarter notes per minute), for rules that think in seconds; 100 if the score has no tempo
    tempo_map = sorted({(round(float(mm.getOffsetBySite(score.flatten())), 4), float(mm.getQuarterBPM()))
                        for mm in score.flatten().getElementsByClass(tempo.MetronomeMark)
                        if mm.getQuarterBPM()}) or [(0.0, 100.0)]

    def seconds_per_quarter(t: float) -> float:
        bpm = tempo_map[0][1]
        for off, mark in tempo_map:
            if off <= t + 1e-6:
                bpm = mark
        return 60.0 / bpm

    voice_events, all_boundaries = extract_voice_events(part_map, order)
    key_map = build_key_map(score, voice_events, measures, ly_path)
    issues.extend(check_brass_keys(key_map, measures, (ly_path or midi_path).name))
    slice_records = build_vertical_slices(voice_events, all_boundaries, order)

    # Per-voice range, endurance, and brass mechanics checks
    for voice_name in order:
        events = voice_events[voice_name]
        if not events:
            issues.append(Issue("ERROR", "empty-part", voice_name, "Part has no notes"))
            continue

        lo_str, hi_str = role_limit(VOICE_RANGES, voice_name)
        lo_midi = pitch.Pitch(lo_str).midi
        hi_midi = pitch.Pitch(hi_str).midi
        ext_hi_str = role_limit(EXTENDED_HIGH, voice_name)
        ext_hi_midi = pitch.Pitch(ext_hi_str).midi if ext_hi_str else hi_midi
        flex_lo_str, flex_hi_str = role_limit(FLEX_SAFE_RANGES, voice_name)
        flex_lo_midi = pitch.Pitch(flex_lo_str).midi
        flex_hi_midi = pitch.Pitch(flex_hi_str).midi

        for start, _end, _dur, p, _vel in events:
            if p.midi < lo_midi or p.midi > ext_hi_midi:
                issues.append(
                    Issue(
                        "ERROR",
                        "instrument-range",
                        f"{voice_name} {format_loc(start, measures)}",
                        f"{p.nameWithOctave} outside {voice_name} range ({lo_str}-{ext_hi_str or hi_str})",
                    )
                )
            elif p.midi > hi_midi:
                issues.append(
                    Issue(
                        "WARN",
                        "instrument-range-high",
                        f"{voice_name} {format_loc(start, measures)}",
                        f"{p.nameWithOctave} above community {voice_name} ceiling {hi_str} (within extended ceiling {ext_hi_str})",
                    )
                )
            elif flex_safe and (p.midi < flex_lo_midi or p.midi > flex_hi_midi):
                issues.append(
                    Issue(
                        "WARN",
                        "flex-safe-range",
                        f"{voice_name} {format_loc(start, measures)}",
                        f"{p.nameWithOctave} outside Flex-5 swap-safe range ({flex_lo_str}-{flex_hi_str})",
                    )
                )

        # Tier 2: Endurance (consecutive sounding stretch without a rest >= 0.5 beats)
        run_start, run_end = events[0][0], events[0][1]
        max_run, max_run_start = run_end - run_start, run_start
        for start, end, _dur, _p, _v in events[1:]:
            if start - run_end < 0.5:
                run_end = max(run_end, end)
            else:
                if run_end - run_start > max_run:
                    max_run, max_run_start = run_end - run_start, run_start
                run_start, run_end = start, end
        if run_end - run_start > max_run:
            max_run, max_run_start = run_end - run_start, run_start
        run_bars = max_run / bar_len_at(max_run_start)
        if run_bars > 10.0 + 1e-6:
            issues.append(
                Issue(
                    "WARN",
                    "brass-endurance",
                    f"{voice_name} {format_loc(max_run_start, measures)}",
                    f"Plays {run_bars:.1f} consecutive bars without a rest (>= 0.5 beats)",
                )
            )

        # Tier 2: High-register fatigue for Trumpet 1 (> D5) and Horn (> G4)
        high_thresh = {"Trumpet 1": pitch.Pitch("D5").midi, "Horn": pitch.Pitch("G4").midi}.get(voice_name)
        if high_thresh is not None:
            hi_run, hi_start, prev_end = 0.0, 0.0, -999.0
            for start, end, dur, p, _v in events:
                if p.midi > high_thresh:
                    hi_run = (hi_run + dur) if (start - prev_end < 0.5) else dur
                    if start - prev_end >= 0.5:
                        hi_start = start
                    prev_end = end
                    if hi_run / bar_len_at(hi_start) > 2.0 + 1e-6:
                        issues.append(
                            Issue(
                                "WARN",
                                "high-register-fatigue",
                                f"{voice_name} {format_loc(hi_start, measures)}",
                                f"Sustained high register (> {'D5' if voice_name == 'Trumpet 1' else 'G4'}) for {hi_run / bar_len_at(hi_start):.1f} bars",
                            )
                        )
                        hi_run = -999.0
                else:
                    hi_run = 0.0

        # Tier 2: Tuba low-register agility check (fast runs <= 8th below C2) & low tessitura
        if voice_name == "Tuba":
            c2_midi = pitch.Pitch("C2").midi
            total_tuba_dur = sum(dur for _s, _e, dur, _p, _v in events)
            low_tuba_dur = sum(dur for _s, _e, dur, p, _v in events if p.midi < c2_midi)
            if total_tuba_dur > 0 and (low_tuba_dur / total_tuba_dur) > 0.30:
                issues.append(
                    Issue(
                        "WARN",
                        "tuba-low-tessitura",
                        "Tuba",
                        f"{low_tuba_dur / total_tuba_dur:.0%} of Tuba duration sits below C2; keep most bass writing in C2-Bb2 for clean acoustic and MIDI tone",
                    )
                )
            low_fast_count, low_fast_start, prev_end = 0, 0.0, -999.0
            for start, end, dur, p, _v in events:
                if p.midi < c2_midi and dur <= 0.5:
                    if start - prev_end <= 0.1:
                        low_fast_count += 1
                    else:
                        if low_fast_count >= 3:
                            issues.append(
                                Issue(
                                    "WARN",
                                    "tuba-muddy-run",
                                    f"Tuba {format_loc(low_fast_start, measures)}",
                                    f"Fast low run ({low_fast_count} consecutive <= 8th notes below C2); muddy on large-bore tuba",
                                )
                            )
                        low_fast_count, low_fast_start = 1, start
                    prev_end = end
                else:
                    if low_fast_count >= 3:
                        issues.append(
                            Issue(
                                "WARN",
                                "tuba-muddy-run",
                                f"Tuba {format_loc(low_fast_start, measures)}",
                                f"Fast low run ({low_fast_count} consecutive <= 8th notes below C2); muddy on large-bore tuba",
                            )
                        )
                    low_fast_count = 0
            if low_fast_count >= 3:
                issues.append(
                    Issue(
                        "WARN",
                        "tuba-muddy-run",
                        f"Tuba {format_loc(low_fast_start, measures)}",
                        f"Fast low run ({low_fast_count} consecutive <= 8th notes below C2); muddy on large-bore tuba",
                    )
                )

        # Tier 2 (Flex-safe): Fast 16th-note runs in Parts 4-5
        if flex_safe and family[voice_name] in {"trombone", "tuba"}:
            fast16_count, fast16_start, prev_end = 0, 0.0, -999.0
            for start, end, dur, _p, _v in events:
                if dur <= 0.25:
                    if start - prev_end <= 0.05:
                        fast16_count += 1
                    else:
                        if fast16_count >= 4:
                            issues.append(
                                Issue(
                                    "WARN",
                                    "flex-safe-articulation",
                                    f"{voice_name} {format_loc(fast16_start, measures)}",
                                    f"Rapid 16th-note run ({fast16_count} notes) in {voice_name}; hard to align across Flex-5 substitutions",
                                )
                            )
                        fast16_count, fast16_start = 1, start
                    prev_end = end
                else:
                    if fast16_count >= 4:
                        issues.append(
                            Issue(
                                "WARN",
                                "flex-safe-articulation",
                                f"{voice_name} {format_loc(fast16_start, measures)}",
                                f"Rapid 16th-note run ({fast16_count} notes) in {voice_name}; hard to align across Flex-5 substitutions",
                            )
                        )
                    fast16_count = 0
            if fast16_count >= 4:
                issues.append(
                    Issue(
                        "WARN",
                        "flex-safe-articulation",
                        f"{voice_name} {format_loc(fast16_start, measures)}",
                        f"Rapid 16th-note run ({fast16_count} notes) in {voice_name}; hard to align across Flex-5 substitutions",
                    )
                )

        # Tier 2: Melodic lip leaps & Trombone slide jumps
        for (s1, e1, d1, p1, _v1), (s2, _e2, d2, p2, _v2) in zip(events, events[1:]):
            gap = s2 - e1
            leap = abs(p2.midi - p1.midi)
            loc = f"{voice_name} {format_loc(s2, measures)}"

            if family[voice_name] in {"trumpet", "horn"} and gap <= 0.05:
                if leap > 12:
                    issues.append(
                        Issue(
                            "WARN",
                            "wide-lip-leap",
                            loc,
                            f"Leap > octave ({p1.nameWithOctave} -> {p2.nameWithOctave}, {leap} semitones)",
                        )
                    )
                elif leap >= 9 and d1 <= 1.0:
                    issues.append(
                        Issue(
                            "WARN",
                            "wide-lip-leap",
                            loc,
                            f"Fast wide leap ({p1.nameWithOctave} -> {p2.nameWithOctave}, {leap} semitones)",
                        )
                    )

            if family[voice_name] == "trombone" and gap <= 0.25 and (d1 <= 0.5 or d2 <= 0.5) and leap >= 5:
                far_jump = (p1.midi in TBN_POS_1_2 and p2.midi in TBN_POS_6_7) or (
                    p2.midi in TBN_POS_1_2 and p1.midi in TBN_POS_6_7
                )
                if far_jump:
                    issues.append(
                        Issue(
                            "WARN",
                            "trombone-slide-jump",
                            loc,
                            f"Fast wide slide jump ({p1.nameWithOctave} -> {p2.nameWithOctave})",
                        )
                    )

    # Shared theory & voice-leading rules (from linter/common.py)
    issues.extend(check_low_interval_limits(slice_records, measures))
    # Brass pop style (The Story): octave doublings and whole-chord shifts are tools, so parallels
    # are reported only between independent parts in a thin texture (<= 3 parts).
    doubled_lines = find_doubled_lines(voice_events, order, min_notes=3)
    issues.extend(
        check_parallel_5ths_8ves(
            slice_records, order, measures, doubled_lines=doubled_lines, skip_block_shifts=True, max_texture=3
        )
    )
    # doubled-leading-tone is off for brass (decided 2026-12-26): every doubling in "The Story" is
    # deliberate (tune in octaves, 3rd of V going to vi), and a badly resolved leading tone is caught
    # by tendency-resolution and the parallels rule. barbershop_lint.py still uses it.
    issues.extend(check_tendency_resolution(voice_events, slice_records, key_map, "Tuba", measures, order))
    issues.extend(check_chord_completeness(slice_records, measures, min_voices=4, min_beats=2.0))
    issues.extend(check_final_cadence_root(slice_records, "Tuba", min_voices=3))

    # Brass-specific vertical checks (Tuba lowest, Tuba-Trombone spacing, Trumpet crossing, Horn buried, Tutti)
    total_active_beats = 0.0
    tutti_beats = 0.0
    full_harmony_beats = 0.0
    voice_counts: dict[int, float] = {i: 0.0 for i in range(1, len(order) + 1)}
    chord_timeline: list[tuple[str, str, list[str]]] = []

    c4_midi = pitch.Pitch("C4").midi
    c3_midi = pitch.Pitch("C3").midi
    g4_midi = pitch.Pitch("G4").midi
    last_tpt_cross_sig: tuple[int, int] | None = None
    trombones = [v for v in order if family[v] == "trombone"]

    for start, end, meta in slice_records:
        dur = end - start
        total_active_beats += dur
        voice_counts[len(meta)] = voice_counts.get(len(meta), 0.0) + dur
        if len(meta) == len(order):
            tutti_beats += dur
        if len({m[2].pitchClass for m in meta.values()}) >= 3:
            full_harmony_beats += dur

        loc = format_loc(start, measures)
        active = {v: m[2] for v, m in meta.items()}

        if "Tuba" in active:
            tba_p = active["Tuba"]
            for v_name, p in active.items():
                if v_name != "Tuba" and p.midi < tba_p.midi:
                    issues.append(
                        Issue(
                            "ERROR",
                            "tuba-lowest",
                            loc,
                            f"{v_name} ({p.nameWithOctave}) dropped below Tuba ({tba_p.nameWithOctave})",
                        )
                    )

        tbn_here = [active[v] for v in trombones if v in active]
        if "Tuba" in active and tbn_here:
            tba_p, tbn_p = active["Tuba"], min(tbn_here, key=lambda p: p.midi)
            tb_gap = tbn_p.midi - tba_p.midi
            if tb_gap in {5, 6} and tba_p.midi < c3_midi:
                issues.append(
                    Issue(
                        "WARN",
                        "tuba-trombone-spacing",
                        loc,
                        f"Tight Tuba-Trombone interval ({tb_gap} st): {tba_p.nameWithOctave} / {tbn_p.nameWithOctave}",
                    )
                )

        # Brass quintet rule: Trumpet 2 should stay below Trumpet 1
        if "Trumpet 1" in active and "Trumpet 2" in active:
            t1_p, t2_p = active["Trumpet 1"], active["Trumpet 2"]
            if t2_p.midi > t1_p.midi:
                sig = (t2_p.midi, t1_p.midi)
                if sig != last_tpt_cross_sig:
                    issues.append(
                        Issue(
                            "WARN",
                            "trumpet-crossing",
                            loc,
                            f"Trumpet 2 ({t2_p.nameWithOctave}) crossed above Trumpet 1 ({t1_p.nameWithOctave})",
                        )
                    )
                last_tpt_cross_sig = sig
            else:
                last_tpt_cross_sig = None
        else:
            last_tpt_cross_sig = None

        # A horn crowded by the parts directly above and below it in the score
        for idx, hn in enumerate(order):
            if family[hn] != "horn" or idx == 0 or idx == len(order) - 1:
                continue
            above, below = order[idx - 1], order[idx + 1]
            if hn in active and above in active and below in active:
                hn_p = active[hn]
                if c4_midi <= hn_p.midi <= g4_midi:
                    up_dist = abs(active[above].midi - hn_p.midi)
                    down_dist = abs(active[below].midi - hn_p.midi)
                    if 0 < up_dist <= 3 and 0 < down_dist <= 3:
                        issues.append(
                            Issue(
                                "WARN",
                                "horn-buried",
                                loc,
                                f"{hn} ({hn_p.nameWithOctave}) tightly crowded by {SHORT_NAME[above]} "
                                f"({active[above].nameWithOctave}) and {SHORT_NAME[below]} ({active[below].nameWithOctave})",
                            )
                        )

        if len(active) >= 3:
            sorted_pitches = sorted(active.values(), key=lambda p: p.midi)
            ch = chord.Chord(sorted_pitches)
            try:
                symbol = harmony.chordSymbolFigureFromChord(ch)
            except Exception:
                symbol = ch.pitchedCommonName
            voice_str = [active[v].nameWithOctave if v in active else "-" for v in reversed(order)]
            if not chord_timeline or chord_timeline[-1][2] != voice_str:
                chord_timeline.append((loc, symbol, voice_str))

    # Tier 3: Texture variety (tutti ratio <= max_tutti)
    tutti_ratio = (tutti_beats / total_active_beats) if total_active_beats > 0 else 0.0
    if total_active_beats > 0 and tutti_ratio > max_tutti:
        issues.append(
            Issue(
                "WARN",
                "texture-variety",
                "Score",
                f"Tutti (all {len(order)} voices) is {tutti_ratio:.0%} of active music; target <= {max_tutti:.0%} for contrast",
            )
        )

    # Tier 3: Melody fidelity & Flex 5 handoffs (shared) + solo-under-trumpets balance
    mel_issues, melody_matched, melody_total, melody_carriers, melody_segments = (
        check_melody_fidelity_and_handoffs(
            voice_events, ref_midi_path, order, measures, require_handoff=True
        )
    )
    issues.extend(mel_issues)
    tune_source = "reference" if melody_segments else None
    if not melody_segments and tune_spec:
        melody_segments, spec_problem = tune_segments_from_spec(tune_spec, order, measures, voice_events)
        if spec_problem:
            issues.append(Issue("ERROR", "tune-spec", "--tune-part", spec_problem))
        elif melody_segments:
            tune_source = "spec"

    # A horn or trombone tune the trumpets compete with. Calibrated 2026-12-26 on Scharnagl's "The Story":
    # both trumpets may sound over a baritone tune, in its register and at its level, as long as they
    # hold, hit chords, fill its pauses or play softer. Buried = for 2+ bars in a row a trumpet above the
    # tune (or at most a 4th below its lowest note) attacks together with at least half of its notes,
    # at least as loud. A trumpet doubling the tune in unison/octaves reinforces it and does not count.
    trumpets = [v for v in order if family[v] == "trumpet"]

    def doubles_tune(tp: str, carrier: str, b_s: float, b_e: float) -> bool:
        return any({tp, carrier} == {up, lo} and d_s < b_e and d_e > b_s
                   for up, lo, d_s, d_e, _n, _k in doubled_lines)

    def report_buried(carrier: str, run: list) -> None:
        if len(run) < 2:
            return
        parts = [tp for tp in trumpets if any(tp in comp for _num, comp in run)]
        shares = [share for _num, comp in run for share in comp.values()]
        issues.append(
            Issue(
                "WARN",
                "melody-buried",
                f"{carrier} m.{run[0][0]}",
                f"{carrier} tune m.{run[0][0]}-{run[-1][0]} competes with {' + '.join(parts)}: they attack "
                f"together with {min(shares):.0%}-{max(shares):.0%} of its notes at the same or a louder level. "
                "Under a low tune let the trumpets hold, hit chords, fill its pauses or play softer",
            )
        )

    for carrier, seg_s, seg_e, cnt in melody_segments:
        if family[carrier] not in {"horn", "trombone"} or cnt < 4:
            continue
        run: list[tuple[int, dict[str, float]]] = []  # consecutive bars with competing trumpets
        for b_s, b_e, num in measures:
            if b_e <= seg_s or b_s > seg_e:
                continue
            tune = [ev for ev in voice_events[carrier] if b_s <= ev[0] < b_e and seg_s - 0.05 <= ev[0] <= seg_e]
            competing: dict[str, float] = {}
            if len(tune) >= 2:
                t_vel = max(ev[4] for ev in tune)
                t_low = min(ev[3].midi for ev in tune)
                for tp in trumpets:
                    tn = [ev for ev in voice_events[tp] if b_s <= ev[0] < b_e]
                    if not tn or doubles_tune(tp, carrier, b_s, b_e):
                        continue
                    together = sum(1 for t_ev in tune if any(abs(ev[0] - t_ev[0]) <= 0.1 for ev in tn))
                    share = together / len(tune)
                    near = any(ev[3].midi >= t_low - 5 for ev in tn)
                    if share >= 0.5 and near and max(ev[4] for ev in tn) >= t_vel:
                        competing[tp] = share
            if competing:
                run.append((num, competing))
            else:
                report_buried(carrier, run)
                run = []
        report_buried(carrier, run)

    # Holes inside the harmony layer only: the tune on top and parts doubling the bass are other layers
    def tune_part_at(t: float) -> str | None:
        inside = [c for c, s_s, s_e, _n in melody_segments if s_s - 0.05 <= t <= s_e]
        if inside:
            return inside[-1]  # at a handover the newer segment wins
        return next((c for c, s_s, s_e, _n in melody_segments if s_s - 0.05 <= t <= s_e + 0.5), None)

    issues.extend(
        check_upper_spacing_holes(
            slice_records, upper_voices, measures, min_active_voices=4, max_gap=12,
            melody_at=tune_part_at if melody_segments else None, bass_voice="Tuba", doubled_lines=doubled_lines,
            skip_top=not melody_segments,
        )
    )

    # Tier 3: Homophonic block-chord fatigue (rhythmic-variety)
    # Without a tune (no --reference) the tune-based checks are skipped instead of guessing a part.
    tune_known = bool(melody_segments)
    tune_suggestion = None
    if not tune_known:
        stretches = suggest_tune(measures, voice_events, slice_records, order, "Tuba")
        tune_suggestion = stretches_to_spec(stretches) if stretches else None
    skipped_without_tune = [] if tune_known else ["melody-buried", "rhythmic-variety", "rhythmic-independence"]

    def active_melody_voice(t: float) -> str | None:
        for carrier, seg_s, seg_e, _cnt in melody_segments:
            if seg_s - 0.05 <= t <= seg_e + 0.5:
                return carrier
        return None

    # Measured in bars, not quarters, so 6/8 and 3/4 count right: a block note lasts at least half a
    # bar (a half note in 4/4, a dotted quarter in 6/8), and the warning comes after more than 4 bars.
    block_run, block_start, block_reported, prev_slice_end = 0.0, 0.0, False, -999.0  # block_run in bars
    for s_start, s_end, meta in (slice_records if tune_known else []):
        mel_v = active_melody_voice(s_start)
        accomp = {v: m for v, m in meta.items() if v != mel_v}
        bar_len = bar_len_at(s_start)
        is_block = False
        if len(accomp) >= 3:
            starts = [m[0] for m in accomp.values()]
            durs = [m[1] for m in accomp.values()]
            if all(d >= bar_len / 2 - 1e-6 for d in durs) and (max(starts) - min(starts) <= 0.05):
                is_block = True
        if is_block and abs(s_start - prev_slice_end) <= 0.5:
            block_run += (s_end - s_start) / bar_len
            if block_run > 4.0 + 1e-6 and not block_reported:
                issues.append(
                    Issue(
                        "WARN",
                        "rhythmic-variety",
                        format_loc(block_start, measures),
                        "Accompaniment locked in long block chords (all attacking together, each note at least "
                        "half a bar) for more than 4 bars",
                    )
                )
                block_reported = True
        elif is_block:
            block_run, block_start, block_reported = (s_end - s_start) / bar_len, s_start, False
        else:
            block_run, block_reported = 0.0, False
        prev_slice_end = s_end

    # Tier 3: Bass drops (bass-drop). Dropping the bass is a deliberate device: a short break before a
    # new section (Scharnagl, The Story m.68), or a stripped passage where the tune stands bare for a
    # sing-along or a tear-jerking moment, the rest of the band thinning out with it. A forgotten bass
    # sounds different: the others play on as full, busy or loud as before. Each drop (Tuba rests while
    # >= 3 parts sound >= 2 pitch classes) is compared with the 2 bars before it; long drops bar by bar.
    bass_drops = (
        find_bass_drops(voice_events, slice_records, measures, order, tune_part_at if tune_known else None)
        if "Tuba" in order else []
    )
    for d_start, d_end, kind, runs in bass_drops:
        for r_start, r_end, before, during in runs:
            a, b = bar_at(r_start, measures), bar_at(r_end - 1e-3, measures)
            bars = f"m.{a}" if a == b else f"m.{a}-{b}"
            change = f"{before[1]:.1f} -> {during[1]:.1f} parts, {before[0]:.1f} -> {during[0]:.1f} notes/beat"
            if abs(before[2] - during[2]) >= 1:
                change += f", level {before[2]:.0f} -> {during[2]:.0f}"
            issues.append(
                Issue(
                    "WARN",
                    "bass-drop",
                    format_loc(r_start, measures),
                    f"Bass drops out ({bars}) while the band plays on as full or fuller ({change}): that sounds like a "
                    "missing bass, not a stripped moment. Bring the bass back or strip the others too",
                )
            )

    # Energy report (information only): the shape of the piece, section by section
    track_programs = midi_programs(midi_path)
    programs = {v: track_programs.get(part_map[v].partName or "",
                                      getattr(part_map[v].getInstrument(returnDefault=False), "midiProgram", None))
                for v in order}
    energy = energy_rows(measures, voice_events, slice_records, order, seconds_per_quarter, bass_drops,
                         programs, from_lilypond=ly_path is not None, starts=sections)

    # Tier 3: Orchestration metrics (harmonic fullness, workload balance, rhythmic independence)
    harmonic_fullness = (full_harmony_beats / total_active_beats) if total_active_beats > 0 else 0.0
    if total_active_beats > 0 and harmonic_fullness < 0.60:
        issues.append(
            Issue(
                "WARN",
                "harmonic-fullness",
                "Score",
                f"Harmonic fullness (>= 3 pitch classes) is {harmonic_fullness:.0%} of active music; warns below 60% (a lower bound only: full harmony is never a fault)",
            )
        )

    note_counts = {v: len(voice_events[v]) for v in order}
    min_notes = min(note_counts.values()) if note_counts else 0
    max_notes = max(note_counts.values()) if note_counts else 0
    workload_balance = (min_notes / max_notes) if max_notes > 0 else 0.0
    if max_notes > 0 and workload_balance < 0.35:
        busiest = max(note_counts, key=note_counts.get)
        quietest = min(note_counts, key=note_counts.get)
        issues.append(
            Issue(
                "WARN",
                "workload-balance",
                "Score",
                f"Player workload ratio is {workload_balance:.2f} ({quietest}: {min_notes} vs {busiest}: {max_notes} notes); target >= 0.35",
            )
        )

    # Accompaniment rhythmic independence: average Jaccard distance between each part's
    # non-melody onset grid and the active melody onset grid (restricted to bars where
    # that part plays accompaniment, quantized to 1/16 beat).
    def onset_measure(t: float) -> int:
        m_num = 1
        for m_start, _m_end, num in measures:
            if t + 1e-6 >= m_start:
                m_num = num
            else:
                break
        return m_num

    melody_onsets_by_bar: dict[int, set[int]] = {}
    accomp_onsets_by_bar: dict[str, dict[int, set[int]]] = {v: {} for v in order}
    for v_name in order:
        for start, _end, _dur, _p, _vel in voice_events[v_name]:
            q = round(start * 16)
            bar = onset_measure(start)
            if v_name == active_melody_voice(start):
                melody_onsets_by_bar.setdefault(bar, set()).add(q)
            else:
                accomp_onsets_by_bar[v_name].setdefault(bar, set()).add(q)

    part_indep: dict[str, float] = {}
    for v_name in (order if tune_known else []):
        bars = accomp_onsets_by_bar[v_name]
        if not bars:
            continue
        inter_n = 0
        union_n = 0
        for bar, a_set in bars.items():
            m_set = melody_onsets_by_bar.get(bar, set())
            inter_n += len(a_set & m_set)
            union_n += len(a_set | m_set)
        part_indep[v_name] = 1.0 - (inter_n / union_n) if union_n > 0 else 0.0
    rhythmic_independence = (sum(part_indep.values()) / len(part_indep)) if part_indep else None
    if part_indep and rhythmic_independence < 0.25:
        issues.append(
            Issue(
                "WARN",
                "rhythmic-independence",
                "Score",
                f"Accompaniment rhythmic independence vs melody is {rhythmic_independence:.0%}; target >= 25%",
            )
        )

    stats = {
        "roles": order,
        "part_roles": list(zip(names, assigned)),
        "total_active_beats": total_active_beats,
        "tutti_ratio": tutti_ratio,
        "harmonic_fullness": harmonic_fullness,
        "note_counts": note_counts,
        "workload_balance": workload_balance,
        "bass_drops": bass_drops,
        "energy": energy,
        "sections_given": bool(sections),
        "rhythmic_independence": rhythmic_independence,
        "tune_known": tune_known,
        "tune_source": tune_source,
        "tune_spec": tune_spec,
        "tune_suggestion": tune_suggestion,
        "skipped_without_tune": skipped_without_tune,
        "part_independence": part_indep,
        "voice_counts": voice_counts,
        "chord_count": len(chord_timeline),
        "timeline": chord_timeline,
        "melody_matched": melody_matched,
        "melody_total": melody_total,
        "melody_carriers": melody_carriers,
        "melody_segments": melody_segments,
        "doubled_lines": doubled_lines,
        "key_map": key_map,
        "measures": measures,
    }
    return issues, stats


def format_tune_line(stats: dict, reference: str | None) -> str:
    """Where the tune is and where that knowledge comes from, for the report header."""
    if not stats.get("tune_known"):
        why = ("reference matched no notes" if reference
               else "--tune-part not understood, see tune-spec" if stats.get("tune_spec") else "not given")
        return (
            f"unknown ({why}): {', '.join(stats['skipped_without_tune'])} skipped; "
            "spacing-hole leaves out the top part. Tell the linter with --reference FILE or "
            '--tune-part "Trumpet 1" / "Horn:5-17, Trumpet 2:18-20"'
        ) + (
            f'\n      detected from the notes, unconfirmed (check, then pass it): --tune-part "{stats["tune_suggestion"]}"'
            if stats.get("tune_suggestion") else ""
        )
    merged: list[list] = []  # neighbouring stretches of the same part shown as one
    for v, s, e, cnt in stats["melody_segments"]:
        if cnt < 4:
            continue
        if merged and merged[-1][0] == v:
            merged[-1][2] = e
        else:
            merged.append([v, s, e])
    # a stretch ending exactly on a barline belongs to the bar before it
    def bars(s, e):
        a, b = bar_at(s, stats["measures"]), bar_at(e - 1e-3, stats["measures"])
        return f"m.{a}" if a == b else f"m.{a}-{b}"
    segs = [f"{SHORT_NAME[v]} {bars(s, e)}" for v, s, e in merged]
    shown = ", ".join(segs[:10]) + (f", ... ({len(segs)} stretches, see -v)" if len(segs) > 10 else "")
    if stats.get("tune_source") == "spec":
        if stats.get("tune_origin") == "confirmed":
            return f"{shown} (detected from the notes, confirmed by you)"
        given = stats["tune_spec"]
        return f"{shown} (as given: --tune-part \"{given}\")" if len(given) <= 60 else f"{shown} (as given with --tune-part)"
    return f"{shown} (reference {Path(reference).name}, {stats['melody_matched']}/{stats['melody_total']} notes found)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Flex 5 Brass Quintet Linter")
    parser.add_argument("score", help="Path to .ly or .mid score")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print melody handoffs and chord timeline")
    tune_group = parser.add_mutually_exclusive_group()
    tune_group.add_argument("--reference", help="Optional reference melody .ly or .mid for fidelity check")
    tune_group.add_argument("--tune-part", help=TUNE_SPEC_HELP.capitalize())
    parser.add_argument(
        "--no-ask", action="store_true",
        help="Never ask where the tune is, even in a terminal (asked only when neither option is given)",
    )
    parser.add_argument(
        "--energy", action="store_true",
        help="Print the energy report: parts, fullness, notes per second, dynamics, top note and bass per section (also with -v)",
    )
    parser.add_argument(
        "--sections",
        help="Start bars of the sections for the energy report, optionally named, e.g. \"1,5:Verse 1,18:Chorus\" "
             "(default: every 4 bars); sections longer than 8 bars are shown in 4-bar phrases",
    )
    parser.add_argument(
        "--flex-safe",
        action="store_true",
        help="Enforce stricter Flex-5 cross-instrument substitution ranges and articulation rules",
    )
    parser.add_argument(
        "--max-tutti",
        type=float,
        default=0.75,
        help="Maximum allowed tutti (all voices) ratio before warning (default: 0.75)",
    )
    parser.add_argument(
        "--roles",
        help=(
            "Comma-separated role of each part in score order, when the part names do not tell, "
            f"e.g. \"Trumpet 1,Trumpet 2,Trumpet 3,Horn,Trombone,Tuba\". Known: {', '.join(ROLE_ORDER)}"
        ),
    )
    args = parser.parse_args()
    roles = [r.strip() for r in args.roles.split(",")] if args.roles else None
    sections = None
    if args.sections:
        try:
            sections = [(int(tok.split(":", 1)[0]), tok.split(":", 1)[1].strip() if ":" in tok else "")
                        for tok in args.sections.replace(";", ",").split(",") if tok.strip()]
        except ValueError:
            parser.error(f"--sections takes start bars, optionally named, e.g. \"1,5:Verse 1,18:Chorus\" (got {args.sections!r})")

    target = Path(args.score).resolve()
    out_dir = target.parent.parent / "build"
    all_issues: list[Issue] = []
    ly_path: Path | None = None

    if target.suffix == ".ly":
        ly_path = target
        midi_path, compile_issues = compile_lilypond(target, out_dir)
        all_issues.extend(compile_issues)
        if not midi_path.exists():
            for issue in all_issues:
                print(f"[{issue.severity}] {issue.rule} ({issue.location}): {issue.message}")
            return 1
    else:
        midi_path = target

    def run(reference: str | None, tune_part: str | None):
        ref_midi: Path | None = None
        ref_errors: list[Issue] = []
        if reference:
            ref_path = Path(reference).resolve()
            if ref_path.suffix == ".ly":
                ref_midi, ref_issues = compile_lilypond(ref_path, out_dir)
                ref_errors = [ri for ri in ref_issues if ri.severity == "ERROR"]
            else:
                ref_midi = ref_path
        found, st = lint_midi(
            midi_path, ref_midi, ly_path=ly_path, flex_safe=args.flex_safe,
            max_tutti=args.max_tutti, roles=roles, tune_spec=tune_part, sections=sections,
        )
        return ref_errors + found, st

    lint_issues, stats = run(args.reference, args.tune_part)
    # Nobody said where the tune is: offer the detected tune and ask, but only when a person is at
    # the terminal (scripts and agents capture the output; they get the suggestion in the Tune: line)
    if (stats and not stats["tune_known"] and not (args.reference or args.tune_part or args.no_ask)
            and sys.stdin.isatty() and sys.stdout.isatty()):
        suggestion = stats.get("tune_suggestion")
        answer_ref, answer_spec = ask_for_tune(suggestion)
        if answer_ref or answer_spec:
            args.reference, args.tune_part = answer_ref, answer_spec
            lint_issues, stats = run(args.reference, args.tune_part)
            if stats and answer_spec and answer_spec == suggestion:
                stats["tune_origin"] = "confirmed"
    all_issues.extend(lint_issues)

    print(f"=== Flex 5 Brass Quintet Lint: {target.name} ===")
    if stats and stats["roles"] != PART_ORDER:
        print("Roles: " + ", ".join(f"{name or '?'} = {role}" for name, role in stats["part_roles"]))
    if stats:
        summary_parts = [
            f"Chords: {stats['chord_count']}",
            f"Tutti: {stats['tutti_ratio']:.0%}",
            f"Fullness: {stats['harmonic_fullness']:.0%}",
            f"Balance: {stats['workload_balance']:.2f}",
            "Indep: " + (f"{stats['rhythmic_independence']:.0%}" if stats["rhythmic_independence"] is not None else "n/a"),
        ]
        if stats["melody_total"]:
            carriers = ", ".join(f"{k}:{v}" for k, v in stats["melody_carriers"].items())
            summary_parts.append(
                f"Melody fidelity: {stats['melody_matched']}/{stats['melody_total']} ({carriers})"
            )
        print(" | ".join(summary_parts))
        key_lines = format_key_map(stats["key_map"], stats["measures"])
        print("Keys: " + "\n      ".join(key_lines))
        print("Tune: " + format_tune_line(stats, args.reference))

        if args.verbose and stats.get("note_counts"):
            nc_str = ", ".join(f"{k}:{v}" for k, v in stats["note_counts"].items())
            ind_str = ", ".join(f"{k}:{v:.0%}" for k, v in stats["part_independence"].items()) or "tune unknown"
            print(f"\nOrchestration metrics:")
            print(f"  Harmonic fullness (>=3 PCs): {stats['harmonic_fullness']:.0%} (warns below 60%)")
            print(f"  Player workload balance:     {stats['workload_balance']:.2f} ({nc_str})")
            indep = stats["rhythmic_independence"]
            print(f"  Rhythmic independence:       {f'{indep:.0%}' if indep is not None else 'n/a'} ({ind_str})")

        if (args.verbose or args.energy) and stats.get("energy"):
            how = "sections as given" if stats["sections_given"] else "every 4 bars"
            print(f"\nEnergy by section ({how}; information only):")
            for line in format_energy(stats["energy"], len(stats["roles"])):
                print(line)

        if args.verbose and stats.get("bass_drops"):
            print("\nBass drops (Tuba rests while chords sound):")
            labels = {"break": "break (1 bar or less)", "stripped": "stripped: the others thin out too",
                      "plays on": "band plays on (see bass-drop)"}
            for d_start, d_end, kind, _runs in stats["bass_drops"]:
                back = f"bass back at {format_loc(d_end, stats['measures'])}" if d_end < stats["measures"][-1][1] - 1e-3 else "bass does not return"
                print(
                    f"  {format_loc(d_start, stats['measures']):12s} -> "
                    f"{format_loc(d_end, stats['measures']):12s} | {labels[kind]}; {back}"
                )

        if args.verbose and stats.get("melody_segments"):
            print("\nMelody handoffs:")
            for v_name, seg_s, seg_e, cnt in stats["melody_segments"]:
                print(
                    f"  {format_loc(seg_s, stats['measures']):10s} -> "
                    f"{format_loc(seg_e, stats['measures']):10s} | {v_name:10s} ({cnt} notes)"
                )

        if args.verbose and stats.get("doubled_lines"):
            print("\nDoubled lines (unison/octaves, >= 3 notes):")
            for upper, lower, d_start, d_end, n_notes, kind in stats["doubled_lines"]:
                print(
                    f"  {format_loc(d_start, stats['measures']):10s} -> "
                    f"{format_loc(d_end, stats['measures']):10s} | {SHORT_NAME[upper]} + {SHORT_NAME[lower]} "
                    f"{kind} ({n_notes} notes)"
                )

        if args.verbose and stats["timeline"]:
            header = " / ".join(SHORT_NAME[v].replace(" ", "") for v in reversed(stats["roles"]))
            print(f"\nChord timeline ({header}):")
            for loc, sym, voices in stats["timeline"]:
                print(f"  {loc:10s} | {sym:20s} | {' '.join(f'{v:4s}' for v in voices)}")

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

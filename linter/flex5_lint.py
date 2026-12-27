"""Flex 5 Brass Quintet music theory and playability linter (LilyPond + music21).

Also takes bigger brass groups, up to Trumpet 1-3, Horn 1-2, Trombone 1-2 and Tuba. Roles
come from the part names or from --roles.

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

from music21 import chord, converter, harmony, pitch, tempo

_LINTER_DIR = str(Path(__file__).resolve().parent)
if _LINTER_DIR not in sys.path:
    sys.path.insert(0, _LINTER_DIR)

from common import (  # noqa: E402
    Issue,
    KeySpan,
    MeasureSpan,
    VoiceEvent,
    bar_at,
    build_key_map,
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
    extract_voice_events,
    find_doubled_lines,
    format_loc,
    heavy_beats,
)
from tune_detect import suggest_tune  # noqa: E402

# The default quintet; five unnamed parts take these roles in score order.
PART_ORDER = ["Trumpet 1", "Trumpet 2", "Horn", "Trombone", "Tuba"]

# Every role the linter knows, top to bottom. A score uses any of them, each at most once.
ROLE_ORDER = ["Trumpet 1", "Trumpet 2", "Trumpet 3", "Horn", "Horn 2", "Trombone", "Trombone 2", "Tuba"]
ROLE_FAMILY = {role: role.split()[0].lower() for role in ROLE_ORDER}
SHORT_NAME = {role: role.replace("Trumpet", "Tpt").replace("Trombone", "Tbn") for role in ROLE_ORDER}
# Roles beyond the quintet take their range limits from the role named here
INHERITS = {"Trumpet 3": "Trumpet 2", "Horn 2": "Horn", "Trombone 2": "Trombone"}

# Longest stretch a part may play without a place to breathe
BREATH_SECONDS = 10.0

# Register model (concert pitch): comfortable up to COMFORTABLE_TOP, then the upper zone up to the
# VOICE_RANGES top (fine for a while), then WARN up to EXTENDED_HIGH and ERROR above.
VOICE_RANGES: dict[str, tuple[str, str]] = {
    "Trumpet 1": ("F3", "G5"),
    "Trumpet 2": ("F3", "Eb5"),
    "Horn": ("F2", "Bb4"),
    "Trombone": ("E2", "F4"),
    "Tuba": ("E1", "C#3"),
}

EXTENDED_HIGH: dict[str, str] = {
    "Trombone": "Bb4",
    "Tuba": "C4",
}

COMFORTABLE_TOP: dict[str, str] = {
    "Trumpet 1": "D5",
    "Trumpet 2": "C5",
    "Horn": "G4",
    "Trombone": "Eb4",
    "Tuba": "Bb2",
}

# Longest stretch in the upper zone, in bars
UPPER_ZONE_BARS = 2.0
UPPER_ZONE_BARS_LEAD = 5.0

# True Flex 5 substitution-safe concert-pitch ranges (brass + woodwind + string swap safe)
FLEX_SAFE_RANGES: dict[str, tuple[str, str]] = {
    "Trumpet 1": ("Bb3", "F5"),
    "Trumpet 2": ("G3", "C5"),
    "Horn": ("C3", "G4"),
    "Trombone": ("Bb2", "D4"),
    "Tuba": ("C2", "C#3"),
}

# Classic Bb tenor trombone slide-position traps (concert MIDI pitch)
TBN_POS_1_2 = {
    34, 41, 46, 50, 53, 56, 58, 60, 62, 65,  # 1st pos partials
    33, 40, 45, 49, 52, 55, 57, 59, 61, 64,  # 2nd pos partials (excl. E2 which is 7th)
} - {40, 41}
TBN_POS_6_7 = {40, 41, 47, 48}  # E2 (7th), F2 (6th), B2 (7th), C3 (6th)


def check_brass_keys(key_map: list[KeySpan], measures: list[MeasureSpan]) -> list[Issue]:
    return [
        Issue(
            "WARN",
            "brass-friendly-key",
            f"m.{bar_at(k.start, measures)}",
            f"Concert key {k.name} has {k.sharps} sharps; flat keys (Bb, Eb, F, Ab) suit brass better",
        )
        for k in key_map
        if k.sharps > 1
    ]


def role_limit(table: dict, role: str):
    return table.get(role) or table.get(INHERITS.get(role))


# Checked in this order: "Flügelhorn" is a trumpet, "Bass trombone" a trombone.
FAMILY_WORDS = {
    "trumpet": ("trumpet", "trompete", "tpt", "cornet", "kornett", "flugel", "flügel"),
    "trombone": ("trombone", "posaune", "tbn"),
    "horn": ("horn", "bariton", "euphonium", "hn"),
    "tuba": ("tuba", "bass", "tba"),
}


def guess_role(name: str, taken: list[str | None]) -> str | None:
    """Role for a part name such as 'Trumpet 2', 'Posaune' or 'Baritone'.

    A name without a number gets the first role of its family that is not taken."""
    family = next((f for f, words in FAMILY_WORDS.items() if any(w in name.lower() for w in words)), None)
    number = re.search(r"\d+", name)
    if family and number:
        base = family.capitalize()
        role = base if number.group() == "1" and base in ROLE_ORDER else f"{base} {number.group()}"
        return role if role in ROLE_ORDER else None
    return next((r for r in ROLE_ORDER if ROLE_FAMILY[r] == family and r not in taken), None)


def assign_roles(names: list[str], given: list[str] | None = None) -> list[str]:
    """One role per part, in score order. Raises ValueError when the roles are unclear."""
    hint = f"pass --roles (known: {', '.join(ROLE_ORDER)})"
    if given:
        roles = given
    else:
        # numbered names first, so the others only get what is left
        roles = [guess_role(n, []) if re.search(r"\d", n) else None for n in names]
        for i, name in enumerate(names):
            if not re.search(r"\d", name):
                roles[i] = guess_role(name, roles)
        if len(names) == len(PART_ORDER):
            roles = [r or PART_ORDER[i] for i, r in enumerate(roles)]
    if len(roles) != len(names) or any(r not in ROLE_ORDER for r in roles) or len(set(roles)) != len(roles):
        found = ", ".join(f"{n or '?'} = {r or '?'}" for n, r in zip(names, roles))
        raise ValueError(f"{len(names)} parts need one role each, no role twice, got {found}; {hint}")
    return roles


def parse_tune_part(
    spec: str, order: list[str], measures: list[MeasureSpan], voice_events: dict[str, list[VoiceEvent]]
) -> list[tuple[str, float, float, int]]:
    """Melody segments (part, start, end, notes) from --tune-part. Raises ValueError when it makes no sense."""
    piece_end = max(ev[1] for events in voice_events.values() for ev in events)
    last_bar = bar_at(piece_end - 1e-3, measures)
    bar_span = {num: (start, end) for start, end, num in measures if num <= last_bar}
    segments = []
    for item in spec.split(","):
        part, _, bars = (s.strip() for s in item.partition(":"))
        role = next((r for r in order if part.lower() in (r.lower(), SHORT_NAME[r].lower())), None)
        found = re.fullmatch(r"(\d+)(?:-(\d+))?", bars or f"1-{last_bar}")
        if role is None or not found:
            raise ValueError(f"'{item.strip()}' not understood, use e.g. \"Horn:5-17\" (parts: {', '.join(order)})")
        first, last = int(found[1]), int(found[2] or found[1])
        if first not in bar_span or last not in bar_span or last < first:
            raise ValueError(f"'{item.strip()}' is outside the score (bars 1-{last_bar})")
        start, end = bar_span[first][0], bar_span[last][1]
        segments.append((role, start, end, sum(start <= ev[0] < end for ev in voice_events[role])))
    return sorted(segments, key=lambda seg: seg[1])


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
    flex_safe: bool = False,
    max_tutti: float = 0.75,
    roles: list[str] | None = None,
    tune_part: str | None = None,
) -> tuple[list[Issue], dict[str, object]]:
    score = converter.parse(str(midi_path))
    parts = list(score.parts)
    issues: list[Issue] = []

    names = [part.partName or "" for part in parts]
    try:
        assigned = assign_roles(names, roles)
    except ValueError as exc:
        return [Issue("ERROR", "part-roles", midi_path.name, str(exc))], {}

    part_map: dict[str, object] = dict(zip(assigned, parts))
    order = [r for r in ROLE_ORDER if r in part_map]  # top to bottom
    upper_voices = [r for r in reversed(order) if r != "Tuba"]

    measures = build_measure_map(score)

    # Bar length (quarters) at offset t: rules count in real bars, so 6/8 and 3/4 count right
    def bar_len_at(t: float) -> float:
        return next((m_e - m_s for m_s, m_e, _n in measures if m_s - 1e-6 <= t < m_e), 4.0)

    tempos = [
        (float(mark.offset), mark.getQuarterBPM())
        for mark in score.flatten().getElementsByClass(tempo.MetronomeMark)
        if mark.getQuarterBPM()
    ]

    def seconds_per_quarter(t: float) -> float:
        return 60.0 / next((bpm for start, bpm in reversed(tempos) if start <= t + 1e-6), 100.0)

    voice_events, all_boundaries = extract_voice_events(part_map, order)
    key_map = build_key_map(score)
    issues.extend(check_brass_keys(key_map, measures))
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
                        f"{p.nameWithOctave} above the {voice_name} upper zone (top {hi_str}; extended ceiling {ext_hi_str})",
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

        # Tier 2: Breathing. Players also breathe by clipping a long note or dropping a repeated one.
        run_start = events[0][0]
        longest = (0.0, 0.0, 0.0)  # seconds, start, end
        for ev, nxt in zip(events, [*events[1:], None]):
            if nxt is None or nxt[0] - ev[1] >= 0.5 or ev[2] >= 2.0 or nxt[3].midi == ev[3].midi:
                longest = max(longest, ((ev[1] - run_start) * seconds_per_quarter(run_start), run_start, ev[1]))
                run_start = nxt[0] if nxt else 0.0
        seconds, start, end = longest
        if seconds > BREATH_SECONDS:
            issues.append(
                Issue(
                    "WARN",
                    "brass-endurance",
                    f"{voice_name} {format_loc(start, measures)}",
                    f"{seconds:.1f} s up to m.{bar_at(end - 1e-3, measures)} without a rest, a long note or a "
                    f"repeated note to breathe; at most {BREATH_SECONDS:g} s",
                )
            )

        # Tier 2: Too long in the upper zone. Notes less than half a beat apart are one stretch.
        comfortable = role_limit(COMFORTABLE_TOP, voice_name)
        allowed = UPPER_ZONE_BARS_LEAD if voice_name == "Trumpet 1" else UPPER_ZONE_BARS
        stretches: list[list[float]] = []
        for start, end, _dur, p, _v in events:
            if p.midi <= pitch.Pitch(comfortable).midi:
                continue
            if stretches and start - stretches[-1][1] < 0.5:
                stretches[-1][1] = end
            else:
                stretches.append([start, end])
        for start, end in stretches:
            bars = (end - start) / bar_len_at(start)
            if bars > allowed + 1e-6:
                issues.append(
                    Issue(
                        "WARN",
                        "high-register-fatigue",
                        f"{voice_name} {format_loc(start, measures)}",
                        f"{bars:.1f} bars above {comfortable} without a break; at most {allowed:g}",
                    )
                )

        # Tier 2: Tuba low-register agility check (fast runs <= 8th below C2)
        if voice_name == "Tuba":
            c2_midi = pitch.Pitch("C2").midi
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
        if flex_safe and ROLE_FAMILY[voice_name] in {"trombone", "tuba"}:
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

            # Quick 6ths and octaves are everyday leaps, 7ths are the hard ones
            quick_7th = leap in {10, 11} and d1 <= 1.0
            if ROLE_FAMILY[voice_name] in {"trumpet", "horn"} and gap <= 0.05 and (leap > 12 or quick_7th):
                kind = "Quick 7th" if quick_7th else "Leap > octave without a rest"
                issues.append(
                    Issue("WARN", "wide-lip-leap", loc, f"{kind} ({p1.nameWithOctave} -> {p2.nameWithOctave})")
                )

            if ROLE_FAMILY[voice_name] == "trombone" and gap <= 0.25 and (d1 <= 0.5 or d2 <= 0.5) and leap >= 5:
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
    doubled_lines = find_doubled_lines(voice_events, order)
    issues.extend(check_low_interval_limits(slice_records, measures, voice_events, heavy_beats(score, measures)))
    issues.extend(check_parallel_5ths_8ves(slice_records, order, measures, doubled_lines))
    issues.extend(check_tendency_resolution(voice_events, slice_records, key_map, "Tuba", measures, order))
    issues.extend(check_chord_completeness(slice_records, measures, min_voices=4, min_beats=2.0))
    issues.extend(check_final_cadence_root(slice_records, "Tuba", min_voices=3))

    # Brass-specific vertical checks (Tuba lowest, Tutti)
    total_active_beats = 0.0
    tutti_beats = 0.0
    full_harmony_beats = 0.0
    voice_counts: dict[int, float] = {i: 0.0 for i in range(1, len(order) + 1)}
    chord_timeline: list[tuple[str, str, list[str]]] = []

    c4_midi = pitch.Pitch("C4").midi
    g4_midi = pitch.Pitch("G4").midi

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

    # A horn boxed in by the parts directly above and below it. Passing notes are fine, a held cluster is not.
    for above, horn, below in zip(order, order[1:], order[2:]):
        if ROLE_FAMILY[horn] != "horn":
            continue
        clusters: list[list] = []  # [start, end, sounding notes]
        for start, end, meta in slice_records:
            if not {above, horn, below} <= meta.keys():
                continue
            horn_midi = meta[horn][2].midi
            if c4_midi <= horn_midi <= g4_midi and all(0 < abs(meta[v][2].midi - horn_midi) <= 3 for v in (above, below)):
                if clusters and abs(clusters[-1][1] - start) <= 0.01:
                    clusters[-1][1] = end
                else:
                    clusters.append([start, end, meta])
        for start, end, meta in clusters:
            if end - start >= 1.0 - 1e-6:
                notes = [f"{SHORT_NAME[v]} {meta[v][2].nameWithOctave}" for v in (above, horn, below)]
                issues.append(
                    Issue(
                        "WARN",
                        "horn-buried",
                        format_loc(start, measures),
                        f"{horn} boxed in for {end - start:g} beat(s): {' / '.join(notes)}",
                    )
                )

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
    if tune_part:
        try:
            melody_segments = parse_tune_part(tune_part, order, measures, voice_events)
        except ValueError as exc:
            issues.append(Issue("ERROR", "tune-part", "--tune-part", str(exc)))
    # Without a tune the rules that need it are skipped
    tune_known = bool(melody_segments)
    tune_suggestion = None if tune_known else suggest_tune(measures, voice_events, slice_records, order, "Tuba")

    def tune_part_at(t: float) -> str | None:
        # reversed: at a handover the new part wins
        return next((v for v, start, end, _n in reversed(melody_segments) if start - 0.05 <= t <= end + 0.5), None)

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
        if ROLE_FAMILY[carrier] not in {"horn", "trombone"} or cnt < 4:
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

    issues.extend(
        check_upper_spacing_holes(
            slice_records, upper_voices, measures, "Tuba", doubled_lines, tune_part_at if tune_known else None
        )
    )

    # Tier 3: Homophonic block-chord fatigue (rhythmic-variety)
    # Measured in bars, not quarters, so 6/8 and 3/4 count right: a block note lasts at least half a
    # bar (a half note in 4/4, a dotted quarter in 6/8), and the warning comes after more than 4 bars.
    block_run, block_start, block_reported, prev_slice_end = 0.0, 0.0, False, -999.0  # block_run in bars
    for s_start, s_end, meta in (slice_records if tune_known else []):
        mel_v = tune_part_at(s_start)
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
    melody_onsets_by_bar: dict[int, set[int]] = {}
    accomp_onsets_by_bar: dict[str, dict[int, set[int]]] = {v: {} for v in order}
    for v_name in order:
        for start, _end, _dur, _p, _vel in voice_events[v_name]:
            q = round(start * 16)
            bar = bar_at(start, measures)
            if v_name == tune_part_at(start):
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
        "rhythmic_independence": rhythmic_independence,
        "tune_suggestion": tune_suggestion,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Flex 5 Brass Quintet Linter")
    parser.add_argument("score", help="Path to .ly or .mid score")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print melody handoffs and chord timeline")
    tune = parser.add_mutually_exclusive_group()
    tune.add_argument("--reference", help="Reference melody .ly or .mid, also checks melody fidelity")
    tune.add_argument(
        "--tune-part",
        help='Who has the tune when there is no reference: "Trumpet 1" or bar ranges "Horn:5-17, Trumpet 2:18-20"',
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

    target = Path(args.score).resolve()
    out_dir = target.parent.parent / "build"
    all_issues: list[Issue] = []

    if target.suffix == ".ly":
        midi_path, compile_issues = compile_lilypond(target, out_dir)
        all_issues.extend(compile_issues)
        if not midi_path.exists():
            for issue in all_issues:
                print(f"[{issue.severity}] {issue.rule} ({issue.location}): {issue.message}")
            return 1
    else:
        midi_path = target

    ref_midi: Path | None = None
    if args.reference:
        ref_path = Path(args.reference).resolve()
        if ref_path.suffix == ".ly":
            ref_midi, ref_issues = compile_lilypond(ref_path, out_dir)
            for ri in ref_issues:
                if ri.severity == "ERROR":
                    all_issues.append(ri)
        else:
            ref_midi = ref_path

    lint_issues, stats = lint_midi(
        midi_path,
        ref_midi,
        flex_safe=args.flex_safe,
        max_tutti=args.max_tutti,
        roles=roles,
        tune_part=args.tune_part,
    )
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
        print("Keys: " + ", ".join(f"{k.name} from m.{bar_at(k.start, stats['measures'])}" for k in stats["key_map"]))
        if not stats["melody_segments"]:
            print("Tune: unknown, so melody-buried, rhythmic-variety and rhythmic-independence are skipped")
            if stats["tune_suggestion"]:
                print(f'      best guess, check it before you pass it: --tune-part "{stats["tune_suggestion"]}"')

        if args.verbose and stats.get("note_counts"):
            nc_str = ", ".join(f"{k}:{v}" for k, v in stats["note_counts"].items())
            ind_str = ", ".join(f"{k}:{v:.0%}" for k, v in stats["part_independence"].items()) or "tune unknown"
            print(f"\nOrchestration metrics:")
            print(f"  Harmonic fullness (>=3 PCs): {stats['harmonic_fullness']:.0%} (warns below 60%)")
            print(f"  Player workload balance:     {stats['workload_balance']:.2f} ({nc_str})")
            indep = stats["rhythmic_independence"]
            print(f"  Rhythmic independence:       {f'{indep:.0%}' if indep is not None else 'n/a'} ({ind_str})")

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

        if args.verbose and stats["doubled_lines"]:
            print("\nDoubled lines (unison or octaves, 3+ notes):")
            for v1, v2, start, end, cnt in stats["doubled_lines"]:
                print(
                    f"  {format_loc(start, stats['measures']):10s} -> "
                    f"{format_loc(end, stats['measures']):10s} | {v1} + {v2} ({cnt} notes)"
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

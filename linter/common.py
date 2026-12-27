"""Shared LilyPond compilation, MIDI slicing, and genre-agnostic music theory rules."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from music21 import chord, converter, key, meter, midi, note, pitch

# LilyPond tonic name -> pitch class (0-11)
LY_PITCH_CLASS: dict[str, int] = {
    "c": 0, "bis": 0,
    "cis": 1, "des": 1,
    "d": 2,
    "dis": 3, "ees": 3, "es": 3,
    "e": 4, "fes": 4,
    "f": 5, "eis": 5,
    "fis": 6, "ges": 6,
    "g": 7,
    "gis": 8, "aes": 8, "as": 8,
    "a": 9,
    "ais": 10, "bes": 10,
    "b": 11, "ces": 11,
}

# Recognized suspended pitch-class sets (relative to root 0) allowed without a 3rd
SUS_SETS = {
    frozenset({0, 2, 7}),
    frozenset({0, 5, 7}),
    frozenset({0, 5, 7, 10}),
    frozenset({0, 2, 5, 7}),
    frozenset({0, 2, 5, 7, 10}),
}

VoiceEvent = tuple[float, float, float, pitch.Pitch, int]  # (start, end, dur, pitch, velocity)
ActiveMeta = dict[str, tuple[float, float, pitch.Pitch, int]]  # voice -> (note_start, note_dur, pitch, vel)
SliceRecord = tuple[float, float, ActiveMeta]
MeasureSpan = tuple[float, float, int]
DoubledLine = tuple[str, str, float, float, int]  # (part, part, start, end, notes)


@dataclass
class Issue:
    severity: str  # "ERROR" | "WARN"
    rule: str
    location: str
    message: str


def find_lilypond() -> str:
    lp_226 = Path(
        r"C:\Users\jobst\AppData\Local\Microsoft\WinGet\Packages"
        r"\LilyPond.LilyPond_Microsoft.Winget.Source_8wekyb3d8bbwe"
        r"\lilypond-2.26.0\bin\lilypond.exe"
    )
    if lp_226.exists():
        return str(lp_226)
    found = shutil.which("lilypond")
    if found:
        return found
    raise FileNotFoundError("lilypond executable not found")


def compile_lilypond(ly_path: Path, out_dir: Path) -> tuple[Path, list[Issue]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = out_dir / ly_path.stem
    cmd = [find_lilypond(), "-o", str(out_prefix), str(ly_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)

    issues: list[Issue] = []
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in combined.splitlines():
        lower = line.lower()
        if "error:" in lower or "fatal error" in lower:
            issues.append(Issue("ERROR", "lilypond-compile", ly_path.name, line.strip()))
        elif "warning:" in lower:
            issues.append(Issue("WARN", "lilypond-compile", ly_path.name, line.strip()))

    if proc.returncode != 0 and not any(i.severity == "ERROR" for i in issues):
        issues.append(
            Issue("ERROR", "lilypond-compile", ly_path.name, f"lilypond exited with {proc.returncode}")
        )

    midi_path = out_prefix.with_suffix(".mid")
    if not midi_path.exists():
        midi_path = out_prefix.with_suffix(".midi")
    return midi_path, issues


@dataclass
class KeySpan:
    start: float  # offset in quarters, inclusive
    tonic_pc: int
    name: str  # e.g. "Db major"
    sharps: int


def build_key_map(score: object) -> list[KeySpan]:
    """Which key applies from where, from the key signatures in the score.

    LilyPond writes every \\key with its mode into the MIDI. A MIDI file without key
    signatures gets one key, guessed from all its notes."""
    signatures: dict[float, key.Key] = {}
    for ks in score.recurse().getElementsByClass(key.KeySignature):
        found = ks if isinstance(ks, key.Key) else ks.asKey("major")
        signatures.setdefault(round(float(ks.getOffsetInHierarchy(score)), 4), found)
    if not signatures:
        signatures[0.0] = score.analyze("key")

    spans: list[KeySpan] = []
    for start, k in sorted(signatures.items()):
        name = f"{k.tonic.name.replace('-', 'b')} {k.mode}"
        if not spans or spans[-1].name != name:
            spans.append(KeySpan(start, k.tonic.pitchClass, name, k.sharps))
    return spans


def tonic_at(key_map: list[KeySpan], t: float) -> int:
    """Tonic pitch class at offset t."""
    return next((k.tonic_pc for k in reversed(key_map) if k.start <= t + 1e-6), key_map[0].tonic_pc)


def bar_at(t: float, measures: list[MeasureSpan]) -> int:
    return next((num for start, _end, num in reversed(measures) if start <= t + 1e-6), 1)


def check_empty_parts(midi_path: Path) -> list[Issue]:
    """music21 drops a part without notes, so look for it in the MIDI tracks. The first track has no notes."""
    midi_file = midi.MidiFile()
    midi_file.open(str(midi_path))
    midi_file.read()
    midi_file.close()
    issues: list[Issue] = []
    for track in midi_file.tracks[1:]:
        names = [ev.data for ev in track.events if ev.type == midi.MetaEvents.SEQUENCE_TRACK_NAME]
        if names and not any(ev.isNoteOn() for ev in track.events):
            name = names[0].decode("utf-8", "replace").strip(" :")
            issues.append(Issue("ERROR", "empty-part", name, "Part has no notes"))
    return issues


def build_measure_map(score: object) -> list[MeasureSpan]:
    """Return list of (start_offset, end_offset, measure_number) handling time signature changes."""
    ts_list = sorted(
        score.parts[0].flatten().getElementsByClass(meter.TimeSignature),
        key=lambda ts: float(ts.offset),
    )
    total_len = float(score.highestTime) + 16.0
    if not ts_list:
        ts_points = [(0.0, 4.0)]
    else:
        ts_points = []
        for ts in ts_list:
            off = round(float(ts.offset), 4)
            bar_len = float(ts.barDuration.quarterLength)
            if ts_points and abs(ts_points[-1][0] - off) < 1e-3:
                ts_points[-1] = (off, bar_len)
            else:
                ts_points.append((off, bar_len))
        if ts_points[0][0] > 1e-3:
            ts_points.insert(0, (0.0, 4.0))

    measures: list[MeasureSpan] = []
    m_num = 1
    for idx, (seg_start, bar_len) in enumerate(ts_points):
        seg_end = ts_points[idx + 1][0] if idx + 1 < len(ts_points) else total_len
        pos = seg_start
        while pos < seg_end - 1e-4:
            next_pos = min(pos + bar_len, seg_end)
            measures.append((round(pos, 4), round(next_pos, 4), m_num))
            m_num += 1
            pos = next_pos
    return measures


def heavy_beats(score: object, measures: list[MeasureSpan]) -> set[float]:
    """Offsets of beat 1 in every bar, plus the half bar in 4/4, 12/8 and 6/8."""
    signatures = sorted(
        ((float(ts.offset), ts) for ts in score.parts[0].flatten().getElementsByClass(meter.TimeSignature)),
        key=lambda item: item[0],
    )
    beats: set[float] = set()
    for start, end, _num in measures:
        beats.add(round(start, 3))
        ts = next((ts for off, ts in reversed(signatures) if off <= start + 1e-3), None)
        if ts is None or ts.beatCount == 4 or (ts.beatCount == 2 and ts.beatDivisionCount == 3):
            beats.add(round((start + end) / 2, 3))
    return beats


def format_loc(
    offset: float,
    measures: list[MeasureSpan] | None = None,
    beats_per_measure: float = 4.0,
) -> str:
    if measures:
        for start, end, m_num in measures:
            if start - 1e-4 <= offset < end - 1e-4:
                beat = (offset - start) + 1.0
                if abs(beat - round(beat)) < 1e-3:
                    return f"m.{m_num} b.{int(round(beat))}"
                return f"m.{m_num} b.{beat:.2f}"
    measure = int(offset // beats_per_measure) + 1
    beat = (offset % beats_per_measure) + 1.0
    if abs(beat - round(beat)) < 1e-3:
        return f"m.{measure} b.{int(round(beat))}"
    return f"m.{measure} b.{beat:.2f}"


def extract_voice_events(
    part_map: dict[str, object],
    part_order: list[str],
) -> tuple[dict[str, list[VoiceEvent]], set[float]]:
    voice_events: dict[str, list[VoiceEvent]] = {}
    all_boundaries: set[float] = set()
    for voice_name in part_order:
        part = part_map[voice_name]
        events: list[VoiceEvent] = []
        for n in part.flatten().notes:
            if isinstance(n, note.Note):
                start = round(float(n.offset), 4)
                dur = round(float(n.quarterLength), 4)
                end = round(start + dur, 4)
                vel = int(n.volume.velocity) if n.volume and n.volume.velocity is not None else 90
                events.append((start, end, dur, n.pitch, vel))
                all_boundaries.add(start)
                all_boundaries.add(end)
        voice_events[voice_name] = events
    return voice_events, all_boundaries


def build_vertical_slices(
    voice_events: dict[str, list[VoiceEvent]],
    all_boundaries: set[float],
    part_order: list[str],
) -> list[SliceRecord]:
    sorted_bounds = sorted(all_boundaries)
    slices: list[SliceRecord] = []
    for start, end in zip(sorted_bounds, sorted_bounds[1:]):
        dur = end - start
        if dur <= 1e-4:
            continue
        mid = start + dur * 0.5
        active_meta: ActiveMeta = {}
        for voice_name in part_order:
            for s, e, d, p, vel in voice_events[voice_name]:
                if s <= mid < e:
                    active_meta[voice_name] = (s, d, p, vel)
                    break
        if active_meta:
            slices.append((start, end, active_meta))
    return slices


def is_sus_chord(pcs: set[int]) -> bool:
    for root_pc in pcs:
        norm = frozenset((pc - root_pc) % 12 for pc in pcs)
        if norm in SUS_SETS:
            return True
    return False


# ---------------------------------------------------------------------------
# Shared genre-agnostic music theory & voice-leading rules
# ---------------------------------------------------------------------------


# Standard low interval limits (concert pitch): semitones -> name and lowest note it may stand on
LOW_INTERVAL_LIMITS: dict[int, tuple[str, str]] = {
    1: ("minor 2nd", "E3"),
    2: ("major 2nd", "Eb3"),
    3: ("minor 3rd", "C3"),
    4: ("major 3rd", "Bb2"),
    5: ("perfect 4th", "Bb2"),
    6: ("tritone", "B2"),
    7: ("perfect 5th", "Bb1"),
    8: ("minor 6th", "G2"),
    9: ("major 6th", "F2"),
    10: ("minor 7th", "F2"),
    11: ("major 7th", "F2"),
}


def check_low_interval_limits(
    slices: list[SliceRecord],
    measures: list[MeasureSpan],
    voice_events: dict[str, list[VoiceEvent]],
    heavy: set[float],
    held_beats: float = 1.0,
) -> list[Issue]:
    """Muddy intervals below LOW_INTERVAL_LIMITS, and minor 2nds above them. One finding per pair of notes.

    A minor 2nd above the table only counts when it is rhythmically heavy. A line passing through
    a held note is normal brass writing."""
    # both notes, as (part, onset) -> [start, end, lower part, lower pitch, upper part, upper pitch]
    pairs: dict[tuple[str, float, str, float], list] = {}
    for start, end, meta in slices:
        by_pitch = sorted(meta.items(), key=lambda kv: kv[1][2].midi)
        for (v_lo, m_lo), (v_hi, m_hi) in zip(by_pitch, by_pitch[1:]):
            interval = m_hi[2].midi - m_lo[2].midi
            limit = LOW_INTERVAL_LIMITS.get(interval)
            if interval == 1 or (limit and m_lo[2].midi < pitch.Pitch(limit[1]).midi):
                pair = pairs.setdefault((v_lo, m_lo[0], v_hi, m_hi[0]), [start, end, v_lo, m_lo[2], v_hi, m_hi[2]])
                pair[1] = end

    def resolves_down(voice: str, onset: float) -> bool:
        events = voice_events[voice]
        for (s1, e1, _d1, p1, _v1), (s2, _e2, _d2, p2, _v2) in zip(events, events[1:]):
            if s1 == onset:
                return s2 - e1 <= 0.5 and p1.midi - p2.midi in {1, 2}
        return False

    issues: list[Issue] = []
    for (_v_lo, on_lo, _v_hi, on_hi), (start, end, v_lo, p_lo, v_hi, p_hi) in pairs.items():
        name, lowest = LOW_INTERVAL_LIMITS[p_hi.midi - p_lo.midi]
        held = end - start
        notes = f"{v_lo} {p_lo.nameWithOctave} / {v_hi} {p_hi.nameWithOctave}"
        if p_lo.midi < pitch.Pitch(lowest).midi:
            severity = "ERROR" if held >= held_beats - 1e-4 else "WARN"
            message = f"Muddy {name} below {lowest}, held {held:g} beat(s): {notes}"
            issues.append(Issue(severity, "low-interval-limit", format_loc(start, measures), message))
            continue
        reasons = []
        if round(start, 3) in heavy:
            held_over = [(v, on) for v, on in ((v_lo, on_lo), (v_hi, on_hi)) if on < start - 1e-3]
            if not held_over or not all(resolves_down(v, on) for v, on in held_over):
                reasons.append("on a heavy beat")
        if abs(on_lo - on_hi) <= 0.05:
            reasons.append("struck together")
        if held > held_beats + 1e-4:
            reasons.append(f"held {held:g} beats")
        if reasons:
            message = f"Minor 2nd clash ({', '.join(reasons)}): {notes}"
            issues.append(Issue("WARN", "minor-second-clash", format_loc(start, measures), message))
    return issues


def find_doubled_lines(
    voice_events: dict[str, list[VoiceEvent]],
    part_order: list[str],
    min_notes: int = 3,
) -> list[DoubledLine]:
    """Stretches where two parts play the same line in unison or octaves for min_notes or more."""
    lines: list[DoubledLine] = []
    for v1, v2 in combinations(part_order, 2):
        second = {round(ev[0], 3): i for i, ev in enumerate(voice_events[v2])}
        run: list[tuple[VoiceEvent, int]] = []  # note of v1, index of the matching note in v2
        for ev in [*voice_events[v1], None]:
            idx = second.get(round(ev[0], 3)) if ev else None
            same = idx is not None and voice_events[v2][idx][3].pitchClass == ev[3].pitchClass
            if same and run and idx == run[-1][1] + 1:
                run.append((ev, idx))
                continue
            if len(run) >= min_notes:
                end = max(run[-1][0][1], voice_events[v2][run[-1][1]][1])
                lines.append((v1, v2, run[0][0][0], end, len(run)))
            run = [(ev, idx)] if same else []
    return sorted(lines, key=lambda line: line[2])


def check_parallel_5ths_8ves(
    slices: list[SliceRecord],
    part_order: list[str],
    measures: list[MeasureSpan],
    doubled_lines: list[DoubledLine],
    max_texture: int = 3,
) -> list[Issue]:
    """Parallel fifths and octaves between independent parts in a thin texture.

    Doubled lines and whole chords moving the same way are brass tools, not faults."""
    issues: list[Issue] = []
    for (_s1, e1, m1), (s2, _e2, m2) in zip(slices, slices[1:]):
        if abs(s2 - e1) > 0.05:
            continue
        if len(m2) > max_texture:
            continue
        if len(m1) >= 3 and set(m1) == set(m2):
            moves = [m2[v][2].midi - m1[v][2].midi for v in m1]
            if min(moves) > 0 or max(moves) < 0:
                continue
        loc = format_loc(s2, measures)
        for i, v1 in enumerate(part_order):
            for v2 in part_order[i + 1 :]:
                if v1 not in m1 or v2 not in m1 or v1 not in m2 or v2 not in m2:
                    continue
                p1a, p2a = m1[v1][2], m1[v2][2]
                p1b, p2b = m2[v1][2], m2[v2][2]
                if p1a.midi == p1b.midi or p2a.midi == p2b.midi:
                    continue
                if (p1b.midi - p1a.midi) * (p2b.midi - p2a.midi) <= 0:
                    continue
                if any(d[:2] == (v1, v2) and d[2] <= s2 <= d[3] for d in doubled_lines):
                    continue
                d1 = abs(p1a.midi - p2a.midi)
                d2 = abs(p1b.midi - p2b.midi)
                if d1 == 0 or d2 == 0:
                    continue
                iv1 = d1 % 12
                iv2 = d2 % 12
                if iv1 == iv2 and iv1 in {0, 7}:
                    kind = "octaves" if iv1 == 0 else "fifths"
                    issues.append(
                        Issue(
                            "WARN",
                            "parallel-5ths-8ves",
                            loc,
                            f"Parallel {kind} between {v1} and {v2} ({p1a.nameWithOctave}/{p2a.nameWithOctave} -> {p1b.nameWithOctave}/{p2b.nameWithOctave})",
                        )
                    )
    return issues


def check_upper_spacing_holes(
    slices: list[SliceRecord],
    upper_voices: list[str],
    measures: list[MeasureSpan],
    bass_voice: str,
    doubled_lines: list[DoubledLine],
    tune_at: Callable[[float], str | None] | None = None,
    min_active_voices: int = 4,
    max_gap: int = 12,
) -> list[Issue]:
    """Gaps wider than max_gap between neighbouring parts of the harmony.

    A tune on top is its own layer and left out. Without tune_at the top part is left out,
    because it may be the tune. A part doubling the bass line counts as bass."""
    issues: list[Issue] = []
    last_reported: set[tuple[str, int, str, int]] = set()
    bass_doubles = [
        (v1 if v2 == bass_voice else v2, start, end)
        for v1, v2, start, end, _n in doubled_lines
        if bass_voice in (v1, v2)
    ]
    for start, _end, meta in slices:
        if len(meta) < min_active_voices:
            last_reported = set()
            continue
        loc = format_loc(start, measures)
        up = sorted(
            (
                (v, meta[v][2])
                for v in upper_voices
                if v in meta and not any(v == d and d_s <= start <= d_e for d, d_s, d_e in bass_doubles)
            ),
            key=lambda kv: kv[1].midi,
        )
        if up and (tune_at is None or tune_at(start) == up[-1][0]):
            up.pop()
        current_holes: set[tuple[str, int, str, int]] = set()
        for (v_lo, p_lo), (v_hi, p_hi) in zip(up, up[1:]):
            gap = p_hi.midi - p_lo.midi
            if gap > max_gap:
                sig = (v_lo, p_lo.midi, v_hi, p_hi.midi)
                current_holes.add(sig)
                if sig not in last_reported:
                    issues.append(
                        Issue(
                            "WARN",
                            "spacing-hole",
                            loc,
                            f"Upper-voice gap of {gap} st (> {max_gap}) between {v_lo} ({p_lo.nameWithOctave}) and {v_hi} ({p_hi.nameWithOctave})",
                        )
                    )
        last_reported = current_holes
    return issues


def check_doubled_leading_tone(
    slices: list[SliceRecord],
    key_map: list[KeySpan],
    measures: list[MeasureSpan],
    min_voices: int = 3,
) -> list[Issue]:
    issues: list[Issue] = []
    last_sig: tuple[tuple[str, ...], tuple[int, ...]] | None = None
    for start, _end, meta in slices:
        if len(meta) < min_voices:
            last_sig = None
            continue
        lt_pc = (tonic_at(key_map, start) - 1) % 12
        lt_voices = tuple(v for v, m in meta.items() if m[2].pitchClass == lt_pc)
        if len(lt_voices) >= 2:
            pitches_sig = tuple(meta[v][2].midi for v in lt_voices)
            sig = (lt_voices, pitches_sig)
            if sig != last_sig:
                issues.append(
                    Issue(
                        "WARN",
                        "doubled-leading-tone",
                        format_loc(start, measures),
                        f"Leading tone doubled across {', '.join(lt_voices)}",
                    )
                )
            last_sig = sig
        else:
            last_sig = None
    return issues


def check_tendency_resolution(
    voice_events: dict[str, list[VoiceEvent]],
    slices: list[SliceRecord],
    key_map: list[KeySpan],
    bass_voice: str,
    measures: list[MeasureSpan],
    part_order: list[str],
    max_breath_gap: float = 1.5,
) -> list[Issue]:
    """Check leading-tone and dominant-7th resolution on V/V7 -> I progressions.

    A move is judged in the key of the chord it lands on, so a dominant just before a key
    change counts in the new key."""
    issues: list[Issue] = []

    def slice_at(t: float) -> ActiveMeta | None:
        for s_start, s_end, meta in slices:
            if s_start - 1e-3 <= t < s_end - 1e-4:
                return meta
        return None

    for v_name in part_order:
        if v_name == bass_voice:
            continue
        events = voice_events.get(v_name, [])
        for (s1, e1, _d1, p1, _v1), (s2, _e2, _d2, p2, _v2) in zip(events, events[1:]):
            if s2 - e1 > max_breath_gap:
                continue
            m1 = slice_at(s1)
            m2 = slice_at(s2)
            if not m1 or not m2 or bass_voice not in m2:
                continue
            # Check only resolutions landing on a tonic chord (bass = tonic of the key there)
            tonic_pc = tonic_at(key_map, s2)
            lt_pc = (tonic_pc - 1) % 12
            dom_pc = (tonic_pc + 7) % 12
            dom7_pc = (tonic_pc + 5) % 12
            if m2[bass_voice][2].pitchClass != tonic_pc:
                continue
            pcs1 = {m[2].pitchClass for m in m1.values()}
            bass1_pc = m1[bass_voice][2].pitchClass if bass_voice in m1 else -1
            is_dominant = (dom_pc in pcs1 and lt_pc in pcs1) and (bass1_pc in {dom_pc, lt_pc})
            if not is_dominant:
                continue

            loc = f"{v_name} {format_loc(s2, measures)}"
            # An inner voice may drop from the leading tone to the 5th while the tune takes the tonic
            last = slice_at(e1 - 1e-3) or m1
            top_voice = max(last, key=lambda v: last[v][2].midi)
            inner_drop_to_fifth = v_name != top_voice and p2.midi == p1.midi - 4
            if p1.pitchClass == lt_pc and p2.midi != p1.midi + 1 and not inner_drop_to_fifth:
                issues.append(
                    Issue(
                        "WARN",
                        "tendency-resolution",
                        loc,
                        f"Leading tone {p1.nameWithOctave} moved to {p2.nameWithOctave} on tonic resolution (expected +1 st up to tonic)",
                    )
                )
            elif p1.pitchClass == dom7_pc and dom7_pc in pcs1 and p2.midi not in {p1.midi - 1, p1.midi - 2}:
                issues.append(
                    Issue(
                        "WARN",
                        "tendency-resolution",
                        loc,
                        f"Dominant 7th {p1.nameWithOctave} moved to {p2.nameWithOctave} on tonic resolution (expected step down)",
                    )
                )
    return issues


def check_chord_completeness(
    slices: list[SliceRecord],
    measures: list[MeasureSpan],
    min_voices: int = 4,
    min_beats: float = 2.0,
) -> list[Issue]:
    issues: list[Issue] = []
    comp_pcs: frozenset[int] | None = None
    comp_start = 0.0
    comp_end = 0.0
    comp_pitches: list[pitch.Pitch] = []

    def flush(pcs: frozenset[int] | None, c_start: float, c_end: float, c_pitches: list[pitch.Pitch]) -> None:
        if pcs is None:
            return
        span = c_end - c_start
        if span < min_beats - 1e-4:
            return
        if len(pcs) <= 2:
            # A 3rd or 6th already has the 3rd in it, only one note or an open 5th/4th is hollow
            if max(pcs) - min(pcs) not in {0, 5, 7}:
                return
            names = "/".join(dict.fromkeys(p.name for p in c_pitches))
            issues.append(
                Issue(
                    "WARN",
                    "chord-completeness",
                    format_loc(c_start, measures),
                    f"Sustained {span:.1f}-beat chord (>= {min_voices} voices) is hollow, only {names}: add the 3rd",
                )
            )
        elif not is_sus_chord(set(pcs)):
            ch_c = chord.Chord(c_pitches)
            root_pc = ch_c.root().pitchClass
            rel = {(pc - root_pc) % 12 for pc in pcs}
            if 3 not in rel and 4 not in rel:
                issues.append(
                    Issue(
                        "WARN",
                        "chord-completeness",
                        format_loc(c_start, measures),
                        f"Sustained {span:.1f}-beat chord ({ch_c.pitchedCommonName}) lacks a 3rd",
                    )
                )

    for s_start, s_end, meta in slices:
        if len(meta) >= min_voices:
            pcs = frozenset(m[2].pitchClass for m in meta.values())
            if comp_pcs == pcs and abs(s_start - comp_end) <= 1e-3:
                comp_end = s_end
            else:
                flush(comp_pcs, comp_start, comp_end, comp_pitches)
                comp_pcs = pcs
                comp_start = s_start
                comp_end = s_end
                comp_pitches = sorted((m[2] for m in meta.values()), key=lambda p: p.midi)
        else:
            flush(comp_pcs, comp_start, comp_end, comp_pitches)
            comp_pcs = None
    flush(comp_pcs, comp_start, comp_end, comp_pitches)
    return issues


def check_final_cadence_root(
    slices: list[SliceRecord],
    bass_voice: str,
    min_voices: int = 3,
) -> list[Issue]:
    last_chord: ActiveMeta | None = None
    for _s, _e, meta in slices:
        if len(meta) >= min_voices:
            last_chord = meta
    if last_chord and bass_voice in last_chord:
        final_pitches = sorted((m[2] for m in last_chord.values()), key=lambda p: p.midi)
        final_ch = chord.Chord(final_pitches)
        if final_ch.root().pitchClass != last_chord[bass_voice][2].pitchClass:
            return [
                Issue(
                    "ERROR",
                    "final-cadence-root",
                    "Final chord",
                    f"{bass_voice} ({last_chord[bass_voice][2].nameWithOctave}) is not the chord root ({final_ch.root().name})",
                )
            ]
    return []


def check_melody_fidelity_and_handoffs(
    voice_events: dict[str, list[VoiceEvent]],
    ref_midi_path: Path | None,
    part_order: list[str],
    measures: list[MeasureSpan],
    require_handoff: bool = False,
) -> tuple[list[Issue], int, int, dict[str, int], list[tuple[str, float, float, int]]]:
    issues: list[Issue] = []
    melody_matched = 0
    melody_total = 0
    melody_carriers: dict[str, int] = {}
    melody_segments: list[tuple[str, float, float, int]] = []

    if ref_midi_path is None or not ref_midi_path.exists():
        return issues, melody_matched, melody_total, melody_carriers, melody_segments

    ref_score = converter.parse(str(ref_midi_path))
    ref_notes = [n for n in ref_score.flatten().notes if isinstance(n, note.Note)]
    melody_total = len(ref_notes)

    note_candidates: list[list[tuple[str, int]]] = []
    prev_ref: tuple[float, float, int] | None = None  # (start, end, midi) of the previous reference note
    for rn in ref_notes:
        r_start = round(float(rn.offset), 4)
        r_end = round(r_start + float(rn.quarterLength), 4)
        r_midi = rn.pitch.midi
        # A reference written from notation may keep a tie as two notes; the score's MIDI holds one.
        tied_on = prev_ref is not None and prev_ref[2] == r_midi and abs(prev_ref[1] - r_start) <= 0.05
        cands: list[tuple[str, int]] = []
        for v_name in part_order:
            for s, e, _d, p, _vel in voice_events[v_name]:
                attacked = abs(s - r_start) <= 0.05
                held_through = tied_on and s <= prev_ref[0] + 0.05 and e >= r_start + 0.05
                if (attacked or held_through) and abs(p.midi - r_midi) in {0, 12}:
                    cands.append((v_name, abs(p.midi - r_midi)))
                    break
        note_candidates.append(cands)
        prev_ref = (r_start, r_end, r_midi)
        if cands:
            melody_matched += 1
        else:
            issues.append(
                Issue(
                    "ERROR",
                    "melody-fidelity",
                    format_loc(r_start, measures),
                    f"Reference melody note {rn.pitch.nameWithOctave} missing at {format_loc(r_start, measures)}",
                )
            )

    def run_len(voice: str, start_idx: int) -> int:
        length = 0
        for j in range(start_idx, len(note_candidates)):
            if any(v == voice for v, _ in note_candidates[j]):
                length += 1
            else:
                break
        return length

    prev_carrier: str | None = None
    for idx, cands in enumerate(note_candidates):
        if not cands:
            prev_carrier = None
            continue
        cand_names = [v for v, _ in cands]
        if prev_carrier in cand_names:
            chosen = prev_carrier
        else:
            chosen = max(
                cands,
                key=lambda item: (run_len(item[0], idx), 1 if item[1] == 0 else 0, -part_order.index(item[0])),
            )[0]
        melody_carriers[chosen] = melody_carriers.get(chosen, 0) + 1
        r_start = round(float(ref_notes[idx].offset), 4)
        if melody_segments and melody_segments[-1][0] == chosen and prev_carrier == chosen:
            v, seg_s, _seg_e, cnt = melody_segments[-1]
            melody_segments[-1] = (v, seg_s, r_start, cnt + 1)
        else:
            melody_segments.append((chosen, r_start, r_start, 1))
        prev_carrier = chosen

    if require_handoff and melody_total >= 16:
        genuine_carriers = {v for v, _s, _e, cnt in melody_segments if cnt >= 4}
        if len(genuine_carriers) < 2:
            sole = next(iter(genuine_carriers), next(iter(melody_carriers), "none"))
            issues.append(
                Issue(
                    "WARN",
                    "melody-handoff",
                    "Score",
                    f"Melody stays in only 1 instrument ({sole}); Flex 5 arrangements should hand the melody across >= 2 instruments",
                )
            )
        elif melody_matched >= 24 and melody_carriers:
            top_voice, top_cnt = max(melody_carriers.items(), key=lambda kv: kv[1])
            top_share = top_cnt / melody_matched
            if top_share > 0.85:
                issues.append(
                    Issue(
                        "WARN",
                        "melody-handoff",
                        "Score",
                        f"{top_voice} carries {top_share:.0%} of the melody; share more phrases with other instruments",
                    )
                )

    return issues, melody_matched, melody_total, melody_carriers, melody_segments

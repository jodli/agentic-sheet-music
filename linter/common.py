"""Shared LilyPond compilation, MIDI slicing, and genre-agnostic music theory rules."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from music21 import chord, converter, key, meter, note, pitch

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


def parse_ly_key(ly_path: Path | None) -> tuple[int, str, str] | None:
    """Return (tonic_pc, mode, ly_tonic_name) from the first \\key declaration in a .ly file."""
    if ly_path is None or not ly_path.exists() or ly_path.suffix != ".ly":
        return None
    text = ly_path.read_text(encoding="utf-8")
    match = re.search(r"\\key\s+([a-z]+)\s+\\(major|minor)", text)
    if not match:
        return None
    tonic_name, mode = match.group(1), match.group(2)
    tonic_pc = LY_PITCH_CLASS.get(tonic_name)
    if tonic_pc is None:
        return None
    return tonic_pc, mode, tonic_name


def detect_key(score: object, ly_path: Path | None = None) -> tuple[int, str]:
    parsed = parse_ly_key(ly_path)
    if parsed is not None:
        return parsed[0], parsed[1]
    analyzed = score.analyze("key")
    return analyzed.tonic.pitchClass, analyzed.mode


# ---------------------------------------------------------------------------
# Key map: which key applies where (a piece may change key)
# ---------------------------------------------------------------------------

# Krumhansl-Kessler key profiles, index 0 = tonic
KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
# Spelling of a key found from the notes alone (no key signature to go by)
MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MINOR_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]


@dataclass
class KeySpan:
    start: float  # offset in quarters, inclusive
    end: float  # offset in quarters, exclusive
    tonic_pc: int
    mode: str  # "major" | "minor"
    name: str  # e.g. "Db major"
    source: str  # where it comes from, shown in the report
    sharps: int | None = None  # key signature, if there is one


def tonic_at(keys: int | list[KeySpan], t: float) -> int:
    """Tonic pitch class at offset t: keys is a fixed tonic or a key map."""
    if isinstance(keys, int):
        return keys
    return key_at(keys, t).tonic_pc


def key_at(key_map: list[KeySpan], t: float) -> KeySpan:
    for span in key_map:
        if span.start - 1e-6 <= t < span.end - 1e-6:
            return span
    return key_map[-1] if t >= key_map[-1].start else key_map[0]


def _pc_profile(voice_events: dict[str, list[VoiceEvent]], start: float, end: float) -> list[float]:
    """Sounding time per pitch class between start and end."""
    prof = [0.0] * 12
    for events in voice_events.values():
        for s, e, _d, p, _v in events:
            overlap = min(e, end) - max(s, start)
            if overlap > 0:
                prof[p.pitchClass] += overlap
    return prof


def _key_fit(prof: list[float], tonic_pc: int, mode: str) -> float:
    """Correlation of a pitch-class profile with the key profile of tonic_pc / mode (-1..1)."""
    ref = KK_MAJOR if mode == "major" else KK_MINOR
    xs = [prof[(tonic_pc + i) % 12] for i in range(12)]
    mx, my = sum(xs) / 12, sum(ref) / 12
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ref))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ref)
    return sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else 0.0


def _signature_name(sharps: int, mode: str) -> str:
    tonic = key.KeySignature(sharps).asKey(mode).tonic.name.replace("-", "b")
    return f"{tonic} {mode}"


def _ly_to_music21(ly_name: str) -> str:
    """LilyPond note name (Dutch) to music21: 'ges' -> 'G-', 'cis' -> 'C#', 'as' -> 'A-', 'es' -> 'E-'."""
    step, rest, acc = ly_name[0].upper(), ly_name[1:], ""
    while rest:
        if rest.startswith("is"):
            acc, rest = acc + "#", rest[2:]
        elif rest.startswith("es"):
            acc, rest = acc + "-", rest[2:]
        elif rest == "s":  # as, es
            acc, rest = acc + "-", ""
        else:
            break
    return step + acc


def bar_at(t: float, measures: list[MeasureSpan]) -> int:
    bar = measures[0][2] if measures else 1
    for m_start, _m_end, num in measures:
        if t + 1e-6 >= m_start:
            bar = num
        else:
            break
    return bar


def build_key_map(
    score: object,
    voice_events: dict[str, list[VoiceEvent]],
    measures: list[MeasureSpan],
    ly_path: Path | None = None,
    mode_margin: float = 0.05,
    window_bars: int = 8,
    min_bars: int = 4,
) -> list[KeySpan]:
    """Which key applies where.

    1. Key signatures in the score (LilyPond writes every \\key into its MIDI). Within each
       signature the notes decide between the stated mode and the relative major/minor; the
       other mode wins only when it fits clearly better (by mode_margin).
    2. No key signatures: the first \\key of the .ly file, if there is one.
    3. Otherwise the notes alone, judged over windows of window_bars bars; a key must last
       at least min_bars bars to count."""
    piece_end = max((e for evs in voice_events.values() for _s, e, _d, _p, _v in evs), default=0.0)
    found: dict[float, tuple[int, str]] = {}
    for part in getattr(score, "parts", []):
        for ks in part.flatten().getElementsByClass(key.KeySignature):
            off = round(float(ks.offset), 3)
            found.setdefault(off, (ks.sharps, getattr(ks, "mode", None) or "major"))
    signatures: list[tuple[float, int, str]] = []
    for off, (sharps, mode) in sorted(found.items()):
        if not signatures or signatures[-1][1] != sharps:
            signatures.append((off, sharps, mode))
    if signatures:
        signatures[0] = (0.0, signatures[0][1], signatures[0][2])
        spans: list[KeySpan] = []
        for i, (off, sharps, stated) in enumerate(signatures):
            end = signatures[i + 1][0] if i + 1 < len(signatures) else max(piece_end, off + 1)
            major_pc = key.KeySignature(sharps).asKey("major").tonic.pitchClass
            pcs = {"major": major_pc, "minor": (major_pc + 9) % 12}
            other = "minor" if stated == "major" else "major"
            prof = _pc_profile(voice_events, off, end)
            mode, source = stated, "key signature"
            if _key_fit(prof, pcs[other], other) > _key_fit(prof, pcs[stated], stated) + mode_margin:
                mode, source = other, f"key signature; {other} from the notes"
            spans.append(KeySpan(off, end, pcs[mode], mode, _signature_name(sharps, mode), source, sharps))
        return spans

    parsed = parse_ly_key(ly_path)
    if parsed is not None:
        tonic_pc, mode, ly_name = parsed
        ly_key = key.Key(_ly_to_music21(ly_name), mode)  # keep the .ly spelling: ges major is not F# major
        name = f"{ly_key.tonic.name.replace('-', 'b')} {mode}"
        return [KeySpan(0.0, max(piece_end, 1.0), tonic_pc, mode, name, "first \\key in the .ly", ly_key.sharps)]

    # Notes only: best key per bar over a window centred on it, then smoothed
    bars = measures or [(0.0, max(piece_end, 1.0), 1)]
    per_bar: list[tuple[int, str]] = []
    half = window_bars // 2
    for idx in range(len(bars)):
        w_start = bars[max(0, idx - half)][0]
        w_end = bars[min(len(bars) - 1, idx + half - 1)][1]
        prof = _pc_profile(voice_events, w_start, w_end)
        per_bar.append(max(((pc, m) for pc in range(12) for m in ("major", "minor")), key=lambda k: _key_fit(prof, *k)))
    runs: list[list] = []  # [first bar index, last bar index, (pc, mode)]
    for idx, k in enumerate(per_bar):
        if runs and runs[-1][2] == k:
            runs[-1][1] = idx
        else:
            runs.append([idx, idx, k])
    merged: list[list] = []
    for run in runs:
        if merged and (run[1] - run[0] + 1 < min_bars or merged[-1][2] == run[2]):
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    if len(merged) > 1 and merged[0][1] - merged[0][0] + 1 < min_bars:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    spans = []
    for first, last, (pc, mode) in merged:
        names = MAJOR_NAMES if mode == "major" else MINOR_NAMES
        spans.append(KeySpan(bars[first][0], bars[last][1], pc, mode, f"{names[pc]} {mode}", "notes"))
    return spans


def format_key_map(key_map: list[KeySpan], measures: list[MeasureSpan]) -> list[str]:
    lines = []
    for span in key_map:
        first = bar_at(span.start, measures)
        last = bar_at(max(span.start, span.end - 1e-3), measures)
        lines.append(f"{span.name:10s} m.{first}-{last} ({span.source})")
    return lines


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


# (segment start, segment end, bar length, [(offset in bar, accent name)]) per time-signature segment
MeterSpan = tuple[float, float, float, list[tuple[float, str]]]


def bar_accents(ts: object) -> list[tuple[float, str]]:
    """Heavy beats of a bar by the standard conventions.

    Beat 1 is always heavy. Medium heavy: the middle of the bar in four-beat metres
    (4/4 beat 3, 12/8 the 7th eighth) and in two-beat compound metres (6/8 the 4th eighth).
    Two- and three-beat simple metres (2/4, 2/2, 3/4, 3/8) and 9/8 have only beat 1."""
    accents = [(0.0, "downbeat")]
    beats = ts.beatCount
    beat_len = float(ts.beatDuration.quarterLength)
    compound = ts.beatDivisionCount == 3
    if beats == 4 or (beats == 2 and compound):
        accents.append((beat_len * beats / 2, "half-bar"))
    return accents


def build_meter_map(score: object) -> list[MeterSpan]:
    """Time-signature segments with their heavy beats (see bar_accents); 4/4 if there is none."""
    ts_list = sorted(
        score.parts[0].flatten().getElementsByClass(meter.TimeSignature),
        key=lambda ts: float(ts.offset),
    )
    total_len = float(score.highestTime) + 16.0
    points: list[tuple[float, object]] = []
    for ts in ts_list:
        off = round(float(ts.offset), 4)
        if points and abs(points[-1][0] - off) < 1e-3:
            points[-1] = (off, ts)
        else:
            points.append((off, ts))
    if not points or points[0][0] > 1e-3:
        points.insert(0, (0.0, meter.TimeSignature("4/4")))
    spans: list[MeterSpan] = []
    for idx, (off, ts) in enumerate(points):
        end = points[idx + 1][0] if idx + 1 < len(points) else total_len
        spans.append((off, end, float(ts.barDuration.quarterLength), bar_accents(ts)))
    return spans


def metric_accent(t: float, meter_map: list[MeterSpan]) -> str | None:
    """'downbeat' or 'half-bar' when t falls on a heavy beat, else None."""
    for seg_start, seg_end, bar_len, accents in meter_map:
        if seg_start - 1e-6 <= t < seg_end - 1e-6:
            pos = (t - seg_start) % bar_len
            for acc_off, name in accents:
                if abs(pos - acc_off) < 1e-3 or abs(pos - acc_off - bar_len) < 1e-3:
                    return name
            return None
    return None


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


# Standard low interval limits (concert pitch): the lowest note an interval may stand on
# before it sounds muddy. Calibrated 2026-12-26 against Scharnagl's brass sextet "The Story":
# nothing there falls below this table, while it does use major 2nds down to F#3-G#3
# (sus/add9 colours) and no minor 2nd below C4.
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
    held_beats: float = 1.0,
    meter_map: list[MeterSpan] | None = None,
    voice_events: dict[str, list[VoiceEvent]] | None = None,
) -> list[Issue]:
    """Neighbouring sounding parts closer than LOW_INTERVAL_LIMITS allows, and minor 2nds above it.

    Low intervals: one finding per pair of notes, an ERROR when the two notes sound together
    for held_beats or longer, a WARN when the clash passes quicker.

    Minor 2nds above the table (minor-second-clash, WARN), one finding per pair of notes,
    only when the clash is rhythmically heavy:
      - it starts on a heavy beat (meter_map: downbeat or half-bar), unless it is a suspension
        (the note held over the beat steps down afterwards; needs voice_events), or
      - both notes are struck together, or
      - it lasts longer than held_beats.
    A line moving through a held note off the heavy beats is a passing clash and is not reported.
    Calibrated 2026-12-26 on "The Story" (Scharnagl): all 19 of its minor 2nds are passing clashes."""
    limits = {iv: (name, lo, pitch.Pitch(lo).midi) for iv, (name, lo) in LOW_INTERVAL_LIMITS.items()}
    timed: list[tuple[float, Issue]] = []
    # (lower part, its note onset, upper part, its note onset) -> [start, end, interval, v_lo, p_lo, v_hi, p_hi]
    open_pairs: dict[tuple[str, float, str, float], list] = {}
    found: list[list] = []
    clash_pairs: dict[tuple[str, float, str, float], list] = {}
    clashes: list[list] = []
    for start, end, meta in slices:
        sorted_items = sorted(meta.items(), key=lambda kv: kv[1][2].midi)
        for (v_lo, m_lo), (v_hi, m_hi) in zip(sorted_items, sorted_items[1:]):
            p_lo, p_hi = m_lo[2], m_hi[2]
            diff = p_hi.midi - p_lo.midi
            if diff in limits and p_lo.midi < limits[diff][2]:
                pair = (v_lo, m_lo[0], v_hi, m_hi[0])
                rec = open_pairs.get(pair)
                if rec is not None and abs(rec[1] - start) <= 1e-3:
                    rec[1] = end
                else:
                    rec = [start, end, diff, v_lo, p_lo, v_hi, p_hi]
                    open_pairs[pair] = rec
                    found.append(rec)
            elif diff == 1:
                pair = (v_lo, m_lo[0], v_hi, m_hi[0])
                rec = clash_pairs.get(pair)
                if rec is not None and abs(rec[1] - start) <= 1e-3:
                    rec[1] = end
                else:
                    rec = [start, end, v_lo, m_lo[0], p_lo, v_hi, m_hi[0], p_hi]
                    clash_pairs[pair] = rec
                    clashes.append(rec)

    def steps_down_after(voice: str, onset: float) -> bool:
        """The note of voice starting at onset is followed by a step down (a resolved suspension)."""
        events = (voice_events or {}).get(voice, [])
        for (s1, e1, _d1, p1, _v1), (s2, _e2, _d2, p2, _v2) in zip(events, events[1:]):
            if abs(s1 - onset) <= 1e-3:
                return s2 - e1 <= 0.5 and p1.midi - p2.midi in {1, 2}
        return False

    for start, end, v_lo, on_lo, p_lo, v_hi, on_hi, p_hi in clashes:
        reasons = []
        accent = metric_accent(start, meter_map) if meter_map else None
        if accent:
            held_over = [(v, on) for v, on in ((v_lo, on_lo), (v_hi, on_hi)) if on < start - 1e-3]
            if not (held_over and all(steps_down_after(v, on) for v, on in held_over)):
                reasons.append(f"on the {accent}")
        if abs(on_lo - on_hi) <= 0.05:
            reasons.append("struck together")
        if end - start > held_beats + 1e-4:
            reasons.append(f"held {end - start:g} beats")
        if reasons:
            timed.append(
                (
                    start,
                    Issue(
                        "WARN",
                        "minor-second-clash",
                        format_loc(start, measures),
                        f"Minor 2nd clash ({', '.join(reasons)}): "
                        f"{v_lo} {p_lo.nameWithOctave} / {v_hi} {p_hi.nameWithOctave}",
                    ),
                )
            )
    for start, end, diff, v_lo, p_lo, v_hi, p_hi in found:
        name, lo_name, _lo_midi = limits[diff]
        held = end - start
        timed.append(
            (
                start,
                Issue(
                    "ERROR" if held >= held_beats - 1e-4 else "WARN",
                    "low-interval-limit",
                    format_loc(start, measures),
                    f"Muddy {name} below {lo_name} ({held:g} beats): "
                    f"{v_lo} {p_lo.nameWithOctave} / {v_hi} {p_hi.nameWithOctave}",
                ),
            )
        )
    timed.sort(key=lambda item: item[0])
    return [issue for _t, issue in timed]


def check_parallel_5ths_8ves(
    slices: list[SliceRecord],
    part_order: list[str],
    measures: list[MeasureSpan],
) -> list[Issue]:
    issues: list[Issue] = []
    for (_s1, e1, m1), (s2, _e2, m2) in zip(slices, slices[1:]):
        if abs(s2 - e1) > 0.05:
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
    min_active_voices: int = 4,
    max_gap: int = 12,
    melody_at: Callable[[float], str | None] | None = None,
    skip_top: bool = False,
) -> list[Issue]:
    """Gaps wider than max_gap between neighbouring parts of the harmony layer.

    skip_top leaves out the top part when the tune is unknown (it may be the tune).

    With melody_at, the part carrying the tune is left out while it is the top part: the space
    between a tune and its accompaniment is a layer, not a hole."""
    issues: list[Issue] = []
    last_reported: set[tuple[str, int, str, int]] = set()
    for start, _end, meta in slices:
        if len(meta) < min_active_voices:
            last_reported = set()
            continue
        loc = format_loc(start, measures)
        harmony = [v for v in upper_voices if v in meta]
        tune = melody_at(start) if melody_at else None
        if tune in harmony and meta[tune][2].midi == max(meta[v][2].midi for v in harmony):
            harmony.remove(tune)
        elif skip_top and melody_at is None and harmony:
            harmony.remove(max(harmony, key=lambda v: meta[v][2].midi))
        up = sorted(((v, meta[v][2]) for v in harmony), key=lambda kv: kv[1].midi)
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
    keys: int | list[KeySpan],
    measures: list[MeasureSpan],
    min_voices: int = 3,
) -> list[Issue]:
    """Leading tone in two or more parts at once; keys is a fixed tonic or a key map."""
    issues: list[Issue] = []
    last_sig: tuple[tuple[str, ...], tuple[int, ...]] | None = None
    for start, _end, meta in slices:
        if len(meta) < min_voices:
            last_sig = None
            continue
        lt_pc = (tonic_at(keys, start) - 1) % 12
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
    keys: int | list[KeySpan],
    bass_voice: str,
    measures: list[MeasureSpan],
    part_order: list[str],
    max_breath_gap: float = 1.5,
) -> list[Issue]:
    """Check leading-tone and dominant-7th resolution on V/V7 -> I progressions.

    keys is a fixed tonic or a key map; a move is judged in the key of the chord it lands on,
    so a dominant just before a key change counts in the new key."""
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
            tonic_pc = tonic_at(keys, s2)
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
            if p1.pitchClass == lt_pc and p2.midi != p1.midi + 1:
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
            issues.append(
                Issue(
                    "WARN",
                    "chord-completeness",
                    format_loc(c_start, measures),
                    f"Sustained {span:.1f}-beat chord (>= {min_voices} voices) has only {len(pcs)} pitch class(es) (missing 3rd)",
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

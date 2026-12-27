"""Energy report: the shape of a piece, section by section. Information only, no findings.

parts    parts playing on average, rests count
full     share of the sounding time with 3+ different notes
notes/s  attacks of all parts per second
level    median MIDI velocity
top      highest note
bass     share of the sounding time the bass plays
"""

from __future__ import annotations

from collections.abc import Callable
from statistics import median

from common import MeasureSpan, SliceRecord, VoiceEvent

DEFAULT_SECTION_BARS = 4


def parse_sections(text: str) -> dict[int, str]:
    """'1:Intro,5:Verse 1,21' -> start bar and name of every section."""
    pairs = (item.partition(":") for item in text.split(","))
    return {int(bar): name.strip() for bar, _, name in pairs}


def energy_report(
    voice_events: dict[str, list[VoiceEvent]],
    slices: list[SliceRecord],
    measures: list[MeasureSpan],
    seconds_per_quarter: Callable[[float], float],
    bass: str,
    sections: dict[int, str] | None = None,
) -> list[str]:
    if not slices:
        return []
    piece_end = slices[-1][1]
    bar_start = {num: start for start, _end, num in measures}
    last_bar = max(num for start, _end, num in measures if start < piece_end)
    names = {1: ""} | (sections or {bar: "" for bar in range(1, last_bar + 1, DEFAULT_SECTION_BARS)})
    firsts = sorted(bar for bar in names if 1 <= bar <= last_bar)
    width = max(len(names[bar]) for bar in firsts)

    lines = [f"{'bars':10s} {'':{width}s} parts  full  notes/s  level  top   bass"]
    for first, following in zip(firsts, [*firsts[1:], last_bar + 1]):
        start, end = bar_start[first], min(bar_start.get(following, piece_end), piece_end)
        parts = full = sounding = bass_time = 0.0
        for s, e, meta in slices:
            overlap = min(end, e) - max(start, s)
            if overlap > 0:
                sounding += overlap
                parts += overlap * len(meta)
                full += overlap * (len({m[2].pitchClass for m in meta.values()}) >= 3)
                bass_time += overlap * (bass in meta)
        label = f"m.{first}-{following - 1}"
        notes = [ev for events in voice_events.values() for ev in events if start <= ev[0] < end]
        if not notes:
            lines.append(f"{label:10s} {names[first]:{width}s} rest")
            continue
        top = max((ev[3] for ev in notes), key=lambda p: p.midi).nameWithOctave.replace("-", "b")
        seconds = (end - start) * seconds_per_quarter(start)
        lines.append(
            f"{label:10s} {names[first]:{width}s} {parts / (end - start):5.1f}  {full / sounding:4.0%}  "
            f"{len(notes) / seconds:7.1f}  {median(ev[4] for ev in notes):5.0f}  {top:4s}  {bass_time / sounding:4.0%}"
        )
    return lines

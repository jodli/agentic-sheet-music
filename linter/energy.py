"""Energy report: the shape of a piece, section by section (information only, no warnings).

Every other rule checks single spots. This table shows the arc instead: where the piece builds,
where it rests, whether the climax is the biggest moment and whether a stripped passage is bare.
One row per section (start bars given, or every 4 bars):

    parts    how many parts play on average (silence counts), with a bar of '#' for the eye
    full     share of the sounding time with >= 3 different notes (harmonic fullness per section)
    notes/s  attacks of all parts per second (tempo-aware, so 6/8 and 4/4 compare)
    dyn      the typical dynamic (held for at least half of the note time), read back from LilyPond's
             MIDI velocities; for other MIDI files the raw velocity, "-" if the file has no dynamics
    peak     the loudest dynamic held for at least 10% of the note time (single accents left out)
    top      the highest sounding note (concert pitch)
    bass     share of the sounding time the bass plays, plus the kind of any bass drop in it
"""

from __future__ import annotations

# LilyPond 2.24 ly/midi-init.ly: dynamic -> share of full volume, and the instrument equalizer,
# which squeezes some instruments into (min, max). Keys are 0-based General MIDI programs.
LILY_VOLUME = [("ppppp", 0.25), ("pppp", 0.34), ("ppp", 0.42), ("pp", 0.49), ("p", 0.55), ("mp", 0.61),
               ("mf", 0.68), ("f", 0.75), ("ff", 0.80), ("fff", 0.85), ("ffff", 0.92), ("fffff", 0.95)]
LILY_EQUALIZER = {56: (0.1, 0.8), 60: (0.1, 0.7)}  # trumpet, french horn
DEFAULT_SECTION_BARS = 4


LILY_EXTRA = (0, 4, 6, 20, 40)  # ly/script-init.ly midi-extra-velocity: accent 20, marcato 40, lighter ones 6/4


def lily_dynamic(velocity: int, program: int | None) -> int:
    """Index into LILY_VOLUME of the dynamic LilyPond most likely wrote for this velocity.

    LilyPond plays a note at int(127 * volume) plus an articulation's extra velocity. A velocity that
    is exactly a dynamic level plus such an amount is read as that level, so accents do not
    show up as louder dynamics. Anything else (hairpins) goes to the nearest level."""
    lo, hi = LILY_EQUALIZER.get(program if program is not None else -1, (0.0, 1.0))
    expected = [int(127 * (lo + vol * (hi - lo))) for _name, vol in LILY_VOLUME]
    for extra in LILY_EXTRA:
        exact = [i for i, e in enumerate(expected) if velocity - extra == e]
        if exact:
            return exact[0]
    return min(range(len(expected)), key=lambda i: abs(velocity - expected[i]))


LONG_SECTION_BARS = 8  # longer sections are split into 4-bar phrases


def section_spans(measures, starts: list[tuple[int, str]] | None):
    """[(first bar, last bar, start offset, end offset, name)] for the given (start bar, name) pairs,
    else every 4 bars. A section longer than 8 bars is split into 4-bar phrases from its start (a
    1-bar remainder joins the last phrase); only the first phrase carries the name."""
    numbers = [n for _s, _e, n in measures]
    if not numbers:
        return []
    if starts:
        named = {b: name for b, name in starts if numbers[0] <= b <= numbers[-1]}
        named.setdefault(numbers[0], "")
        cuts = sorted(named)
    else:
        named = {}
        cuts = [n for n in numbers if n == numbers[0] or (n - 1) % DEFAULT_SECTION_BARS == 0]
    pieces = []
    for i, first in enumerate(cuts):
        last = cuts[i + 1] - 1 if i + 1 < len(cuts) else numbers[-1]
        name = named.get(first, "")
        if starts and last - first + 1 > LONG_SECTION_BARS:
            a = first
            while a <= last:
                b = min(a + DEFAULT_SECTION_BARS - 1, last)
                if last - b == 1:  # a single bar left over joins this phrase
                    b = last
                pieces.append((a, b, name if a == first else ""))
                a = b + 1
        else:
            pieces.append((first, last, name))
    spans = []
    for first, last, name in pieces:
        inside = [(s, e) for s, e, n in measures if first <= n <= last]
        if inside:
            spans.append((first, last, inside[0][0], inside[-1][1], name))
    return spans


def energy_rows(measures, voice_events, slice_records, order, seconds_per_quarter, bass_drops,
                programs: dict[str, int | None], from_lilypond: bool, starts: list[tuple[int, str]] | None = None,
                bass: str = "Tuba"):
    velocities = {ev[4] for v in order for ev in voice_events[v]}
    has_dynamics = len(velocities) > 1
    rows = []
    for first, last, a, b, name in section_spans(measures, starts):
        length = b - a
        parts_time = sounding = full = bass_time = 0.0
        for s, e, meta in slice_records:
            ov = min(b, e) - max(a, s)
            if ov <= 1e-6 or not meta:
                continue
            parts_time += ov * len(meta)
            sounding += ov
            if len({m[2].pitchClass for m in meta.values()}) >= 3:
                full += ov
            if bass in meta:
                bass_time += ov
        notes, dyns, top = 0, [], None
        for v in order:
            for start, _end, dur, p, vel in voice_events[v]:
                if a - 1e-6 <= start < b - 1e-6:
                    notes += 1
                    dyns.append((lily_dynamic(vel, programs.get(v)) if from_lilypond else vel, dur))
                    if top is None or p.midi > top.midi:
                        top = p
        seconds = sum((min(b, t + 0.25) - t) * seconds_per_quarter(t) for t in _grid(a, b))
        if not dyns or not has_dynamics:
            dyn = peak = "-"
        else:
            typical, loudest = _weighted_quantile(dyns, 0.5), _weighted_quantile(dyns, 0.9)
            level = (lambda i: LILY_VOLUME[i][0]) if from_lilypond else (lambda vel: f"v{vel}")
            dyn, peak = level(typical), level(loudest)
        kinds = []
        for d_s, d_e, k, runs in bass_drops:
            if d_s < b - 1e-6 and d_e > a + 1e-6:
                if k != "plays on":
                    kinds.append(k)
                elif any(r_s < b - 1e-6 and r_e > a + 1e-6 for r_s, r_e, _bf, _du in runs):
                    kinds.append("plays on")
                else:
                    kinds.append("stripped")  # the parts of a long drop that do thin out
        bass_share = bass_time / sounding if sounding > 0 else 0.0
        bass_str = f"{bass_share:4.0%}" + (" " + "/".join(dict.fromkeys(kinds)) if kinds else "")
        rows.append({
            "first": first, "last": last, "name": name,
            "parts": parts_time / length if length > 0 else 0.0,
            "full": full / sounding if sounding > 0 else None,
            "notes_s": notes / seconds if seconds else 0.0,
            "dyn": dyn,
            "peak": peak,
            "top": top.nameWithOctave.replace("-", "b") if top is not None else "-",
            "bass": bass_str if bass in order else "-",
        })
    while rows and rows[-1]["full"] is None and rows[-1]["parts"] == 0:
        rows.pop()  # empty bars after the last note
    return rows


def _weighted_quantile(values: list[tuple[int, float]], q: float) -> int:
    """The level below which q of the note time lies (notes weighted by their length). q=0.5 is the
    typical level; q=0.9 the peak without single accented notes (LilyPond plays accents louder)."""
    ordered = sorted(values)
    half = sum(w for _v, w in ordered) * q
    acc = 0.0
    for v, w in ordered:
        acc += w
        if acc >= half - 1e-9:
            return v
    return ordered[-1][0]


def midi_programs(midi_path) -> dict[str, int]:
    """Track name -> first General MIDI program (0-based). music21 drops these on import, but
    LilyPond's equalizer depends on them (midiInstrument \"trumpet\" plays softer than \"tuba\")."""
    from music21 import midi

    out: dict[str, int] = {}
    try:
        mf = midi.MidiFile()
        mf.open(str(midi_path))
        mf.read()
        mf.close()
    except Exception:  # noqa: BLE001 - information only, never let it stop the linter
        return out
    for track in mf.tracks:
        names = [e.data for e in track.events if e.type == midi.MetaEvents.SEQUENCE_TRACK_NAME]
        progs = [e.data for e in track.events if e.type == midi.ChannelVoiceMessages.PROGRAM_CHANGE]
        if names and progs:
            name = names[0].decode("latin-1") if isinstance(names[0], bytes) else str(names[0])
            out.setdefault(name, progs[0])
    return out


def _grid(a: float, b: float):
    t = a
    while t < b - 1e-9:
        yield t
        t += 0.25


def format_energy(rows, n_parts: int) -> list[str]:
    width = max((len(r["name"]) for r in rows), default=0)
    name_col = (lambda s: f"{s:{width}s} ") if width else (lambda s: "")
    lines = [f"  {'bars':9s} {name_col('section')}{'parts':<{2 * n_parts + 5}s} {'full':>4s} {'notes/s':>7s}  "
             f"{'dyn':4s} {'peak':4s} {'top':5s} bass"]
    for r in rows:
        bars = f"m.{r['first']}" if r["first"] == r["last"] else f"m.{r['first']}-{r['last']}"
        bar = "#" * round(r["parts"] * 2)
        full = f"{r['full']:4.0%}" if r["full"] is not None else "   -"
        lines.append(
            f"  {bars:9s} {name_col(r['name'])}{r['parts']:3.1f} {bar:<{2 * n_parts}s} {full} {r['notes_s']:7.1f}  "
            f"{r['dyn']:4s} {r['peak']:4s} {r['top']:5s} {r['bass']}"
        )
    return lines

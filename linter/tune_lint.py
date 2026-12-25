"""Tune linter: checks a lead sheet (.ly with `melody` and `changes`) before it gets arranged.

Without audio it checks bars, form, repeats and tune against chords. With a separated voice track it also
checks every note against what is sung. Same output and exit code as the other linters.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import LY_PITCH_CLASS, Issue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import make_skeleton as mk  # noqa: E402
import song_map as sm  # noqa: E402

QUALITY = {ly: name for name, ly in mk.LY_QUALITY.items()}
TOKEN = re.compile(r"\\tuplet\s+(\d+)/(\d+)|\\mark[^\n\"]*\"([^\"\n]+)\"|\\time\s+(\d+)/(\d+)|\\(?:clef|tempo|bar)[^\n]*|\\key[^\n]*|[{}|]|[^\s{}|]+")
NOTE = re.compile(r"([a-g](?:isis|eses|is|es|s)?|r|R|s)([',]*)(\d+)?(\.*)([:/][^\s~]*)?(~?)")


@dataclass
class Note:
    bar: int
    beat: float  # 0-based inside the bar
    length: float  # including ties
    midi: int

    @property
    def where(self) -> str:
        return f"m.{self.bar} beat {self.beat + 1:.3g}"


def block(text: str, name: str) -> str:
    start = re.search(rf"^{name}\s*=[^{{]*{{", text, re.M)
    if not start:
        raise ValueError(f"the score has no '{name} = {{ ... }}' block")
    depth, i = 1, start.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return re.sub(r"%.*", "", text[start.end(): i - 1])


def read_block(text: str, name: str) -> tuple[list, list[tuple[float, float]], dict[str, int]]:
    """Return (events as (bar, beat, length, token match, tied)), (length, expected) per bar, marks."""
    events, bars, marks = [], [], {}
    beat, last, meter, scale = 0.0, 1.0, 4.0, [1.0]
    pending = 1.0
    for m in TOKEN.finditer(block(text, name)):
        tok = m.group(0)
        if m.group(1):
            pending = int(m.group(2)) / int(m.group(1))
        elif m.group(3):
            marks[m.group(3)] = len(bars) + 1
        elif m.group(4):
            meter = int(m.group(4)) * 4 / int(m.group(5))
        elif tok == "{":
            scale.append(scale[-1] * pending)
            pending = 1.0
        elif tok == "}":
            scale.pop()
        elif tok == "|":
            bars.append((beat, meter))
            beat = 0.0
        elif not tok.startswith("\\"):
            n = NOTE.fullmatch(tok)
            if not n:
                raise ValueError(f"can't read '{tok}' in {name}, bar {len(bars) + 1}")
            if n.group(3):
                last = 4 / int(n.group(3)) * (2 - 0.5 ** len(n.group(4)))
            events.append((len(bars) + 1, beat, last * scale[-1], n, bool(n.group(6))))
            beat += last * scale[-1]
    return events, bars, marks


def read_melody(text: str) -> tuple[list[Note], list[tuple[float, float]], dict[str, int]]:
    events, bars, marks = read_block(text, "melody")
    notes, tied = [], False
    for bar, beat, length, n, tie in events:
        if n.group(1) in ("r", "R", "s"):
            tied = False
            continue
        midi = 48 + LY_PITCH_CLASS[n.group(1)] + 12 * (n.group(2).count("'") - n.group(2).count(","))
        if tied and notes[-1].midi == midi:
            notes[-1].length += length
        else:
            notes.append(Note(bar, beat, length, midi))
        tied = tie
    return notes, bars, marks


def read_chords(text: str) -> tuple[list[tuple[int, float, float, str, frozenset[int]]], list[tuple[float, float]]]:
    """(bar, beat, length, name, pitch classes) per chord."""
    events, bars, _ = read_block(text, "changes")
    out = []
    for bar, beat, length, n, _ in events:
        quality = (n.group(5) or "").split("/+")[0]
        if n.group(1) in ("r", "R", "s"):
            continue
        if quality not in QUALITY:
            raise ValueError(f"can't read chord '{n.group(0)}', bar {bar}")
        root = LY_PITCH_CLASS[n.group(1)]
        out.append((bar, beat, length, sm.NAMES[root] + QUALITY[quality],
                    frozenset((root + i) % 12 for i in sm.CHART_CHORDS[QUALITY[quality]])))
    return out, bars


# --- rules without audio ----------------------------------------------------


def lint_bars(bars: list[tuple[float, float]], what: str) -> list[Issue]:
    return [Issue("ERROR", "bar-length", f"m.{i}", f"{what} has {got:.3g} beats instead of {want:.3g}")
            for i, (got, want) in enumerate(bars, 1) if abs(got - want) > 0.01]


def section_bars(plan: dict) -> dict[str, tuple[int, int]]:
    """First bar and number of bars per section, from the charts."""
    out, bar = {}, 1
    charts = {s["name"]: s.get("chart") for s in plan["sections"]}
    for s in plan["sections"]:
        text = s.get("chart") or charts.get(s.get("same_as"))
        if not text:
            raise ValueError(f"section {s['name']} has no chart, can't count its bars")
        size = len(sm.parse_chart(text))
        out[s["name"]] = (bar, size)
        bar += size
    return out


def lint_form(marks: dict[str, int], n_bars: int, spans: dict[str, tuple[int, int]]) -> list[Issue]:
    issues = []
    for name, (first, _) in spans.items():
        if name not in marks:
            issues.append(Issue("ERROR", "form", name, "Section of the song map is missing in the score"))
        elif marks[name] != first:
            issues.append(Issue("ERROR", "form", name, f"Starts in bar {marks[name]}, the song map says {first}"))
    total = sum(size for _, size in spans.values())
    if n_bars != total:
        issues.append(Issue("ERROR", "form", "score", f"{n_bars} bars, the song map has {total}"))
    return issues


def lint_repeats(notes: list[Note], plan: dict, spans: dict[str, tuple[int, int]]) -> list[Issue]:
    """A section that is the same music should have the same tune, or say that it is varied."""
    issues = []
    for s in plan["sections"]:
        if "same_as" not in s or s.get("tune") == "varied":
            continue
        (a, size), (b, _), up = spans[s["same_as"]], spans[s["name"]], s.get("semitones", 0)
        for i in range(size):
            one = [(n.beat, round(n.length, 2), n.midi + up) for n in notes if n.bar == a + i]
            two = [(n.beat, round(n.length, 2), n.midi) for n in notes if n.bar == b + i]
            if one != two:
                issues.append(Issue("WARN", "repeat-differs", f"m.{b + i}",
                                    f"Tune differs from m.{a + i} ({s['same_as']}), forgotten correction?"))
    return issues


def lint_clashes(notes: list[Note], chords: list) -> list[Issue]:
    """Exposed notes a semitone above a chord tone rub against it. Early arrivals of the next chord are fine."""
    issues = []
    for n in notes:
        over = [i for i, (bar, beat, length, _, _) in enumerate(chords)
                if bar == n.bar and beat - 0.01 <= n.beat < beat + length - 0.01]
        if not over or not (n.length >= 1 or (n.beat % 2 == 0 and n.length >= 0.5)):
            continue
        bar, beat, length, name, tones = chords[over[0]]
        following = chords[over[0] + 1][4] if over[0] + 1 < len(chords) else frozenset()
        early = n.midi % 12 in following and n.beat + n.length >= beat + length - 0.01
        if n.midi % 12 not in tones and (n.midi - 1) % 12 in tones and not early:
            issues.append(Issue("WARN", "tune-chord-clash", n.where,
                                f"{sm.note(n.midi)} is a semitone above {sm.NAMES[(n.midi - 1) % 12]} in {name}"))
    return issues


def lint_open_points(text: str) -> list[Issue]:
    bars = re.findall(r"% m\.(\d+),([^\n]*(?:unsure|uncertain|proposal|approximate|differs)[^\n]*)", text)
    if not bars:
        return []
    return [Issue("WARN", "open-point", f"{len(bars)} bars",
                  "Settle before arranging: " + ", ".join(f"m.{b}" for b, _ in sorted(set(bars), key=lambda x: int(x[0]))))]


# --- rules against the voice ------------------------------------------------


class Voice:
    """Sung pitch over time, placed on the beats of the full recording."""

    def __init__(self, stem: Path, song: sm.Song):
        y, _ = sm.librosa.load(stem, sr=sm.SR, mono=True)
        f0, _, _ = sm.librosa.pyin(y, fmin=70, fmax=600, sr=sm.SR, frame_length=2048, hop_length=512, resolution=0.2)
        level = sm.librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0][: len(f0)]
        midi = sm.librosa.hz_to_midi(f0)
        midi[level < 0.015 * level.max()] = np.nan
        sung = midi[~np.isnan(midi)]
        # singers sit a bit flat or sharp as a whole
        self.midi = midi - float(np.angle(np.exp(2j * np.pi * sung).mean()) / (2 * np.pi))
        self.t = np.arange(len(midi)) * 512 / sm.SR
        self.song = song

    def time(self, beat: float) -> float:
        whole, part, off = int(beat), beat % 1, self.song.grid.offbeat
        swung = part * 2 * off if part <= 0.5 else off + (part - 0.5) * 2 * (1 - off)
        return self.song.time(whole + swung)

    def fit(self, beat: float, length: float, midi: int) -> float | None:
        """Share of the note's time in which the voice is on this pitch, in any octave."""
        inside = (self.t >= self.time(beat) - 0.03) & (self.t < self.time(beat + length) + 0.03)
        sung = self.midi[inside]
        sung = sung[~np.isnan(sung)]
        if len(sung) < 3:
            return None
        return float((np.abs((sung - midi + 6) % 12 - 6) < 0.5).mean())


def lint_voice(notes: list[Note], voice: Voice, spans: dict[str, tuple[int, int]], plan: dict, original: dict) -> list[Issue]:
    issues = []
    sung = {s["name"]: s for s in original["sections"]}
    names = {s["name"]: s for s in plan["sections"]}
    for name, (first, size) in spans.items():
        if name not in sung or names[name].get("same_as") in sung:
            continue  # a repeat is checked together with its original
        passes = [s for s in original["sections"] if s["name"] == name or s.get("same_as") == name]
        lines = [[b for b in voice.song.bars if s["start_beat"] <= b < s["end_beat"]] for s in passes]
        lines = [line for line in lines if len(line) == size]
        if not lines:
            continue
        up = 0
        if "center" in names[name] and "center" in sung[name]:
            up = sm.NAMES.index(names[name]["center"].split()[0]) - sm.NAMES.index(sung[name]["center"].split()[0])

        def best(n: Note, shift: float = 0.0) -> float | None:
            fits = [voice.fit(line[n.bar - first] + n.beat + shift, n.length, n.midi - up) for line in lines]
            return max((f for f in fits if f is not None), default=None)

        # shorter notes are over before the pitch settles
        tune = [n for n in notes if first <= n.bar < first + size and n.length > 0.4]
        for n in tune:
            f = best(n)
            if f is None:
                issues.append(Issue("WARN", "note-not-sung", n.where, f"{sm.note(n.midi)} is written, but nobody sings here"))
            elif f < 0.25:
                issues.append(Issue("WARN", "note-not-sung", n.where, f"{sm.note(n.midi)} is sung only {f:.0%} of its time"))
        for bar in range(first, first + size, 2):
            phrase = [n for n in tune if bar <= n.bar < bar + 2]
            if len(phrase) < 4:
                continue
            score = {k: float(np.mean([best(n, k) or 0 for n in phrase])) for k in (-1, -0.5, 0, 0.5, 1)}
            k = max(score, key=score.get)
            if score[k] > score[0] + 0.12:
                issues.append(Issue("WARN", "tune-shift", f"m.{bar}-{bar + 1}",
                                    f"Fits the voice better {abs(k):g} beat {'earlier' if k < 0 else 'later'} "
                                    f"({score[k]:.0%} against {score[0]:.0%})"))
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune Linter")
    parser.add_argument("score", type=Path, help="Lead sheet (.ly)")
    parser.add_argument("--sections", type=Path, required=True, help="Section file the score is built on (.json)")
    parser.add_argument("--voice", type=Path, help="Separated voice track (analysis/separate.py)")
    parser.add_argument("--voice-sections", type=Path, help="Section file of the sung recording (.json)")
    parser.add_argument("--voice-audio", type=Path, help="The sung recording itself, for the beat grid")
    args = parser.parse_args()
    voice_args = (args.voice, args.voice_sections, args.voice_audio)
    if any(voice_args) and not all(voice_args):
        parser.error("--voice, --voice-sections and --voice-audio belong together")

    print(f"=== Tune Lint: {args.score.name} ===")
    text = args.score.read_text(encoding="utf-8")
    plan = json.loads(args.sections.read_text(encoding="utf-8"))
    issues: list[Issue] = []
    try:
        notes, bars, marks = read_melody(text)
        chords, chord_bars = read_chords(text)
        spans = section_bars(plan)
    except ValueError as err:
        issues.append(Issue("ERROR", "unreadable", args.score.name, str(err)))
    else:
        print(f"{len(bars)} bars | {len(notes)} notes | {len(chords)} chords")
        issues += lint_bars(bars, "Tune") + lint_bars(chord_bars, "Chord line")
        if len(bars) != len(chord_bars):
            issues.append(Issue("ERROR", "form", "score", f"Tune has {len(bars)} bars, chord line {len(chord_bars)}"))
        issues += lint_form(marks, len(bars), spans)
        broken = bool(issues)
        issues += lint_repeats(notes, plan, spans) + lint_clashes(notes, chords) + lint_open_points(text)
        if args.voice and not broken:
            song, evidence = sm.build_map(args.voice_audio, json.loads(args.voice_sections.read_text(encoding="utf-8")))
            issues += lint_voice(notes, Voice(args.voice, song), spans, plan, evidence)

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

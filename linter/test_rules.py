"""One clean 8-bar piece, and for every rule a small change to it that has to trigger the rule.

Run: uv run python linter/test_rules.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from music21 import instrument, key, meter, note, stream, tempo

import barbershop_lint
import common
import docs_lint
import flex5_lint

# One string per bar, notes as pitch/quarters, R is a rest. The tune is in Trumpet 1 (bars 1-4, 8)
# and Horn (5-7). Without Trumpet 1 it is also a clean barbershop quartet.
SCORE = {
    "Trumpet 1": ["B-4/1 C5/.5 D5/.5 B-4/1 F4/1", "A4/1 B-4/.5 C5/.5 A4/1 F4/1"] * 2 + ["R/4"] * 3 + ["B-4/4"],
    "Trumpet 2": ["D4/2 D4/2", "C4/2 C4/2"] * 2 + ["D4/4", "C4/4", "C4/4", "D4/4"],
    "Horn": ["B-3/2 B-3/2", "A3/2 A3/2"] * 2 + ["B-3/1 C4/1 D4/1 B-3/1", "A3/1 G3/1 A3/1 F3/1", "A3/1 G3/1 A3/2", "B-3/4"],
    "Trombone": ["D3/2 F3/2", "E-3/2 E-3/2"] * 3 + ["E-3/2 E-3/2", "D3/4"],
    "Tuba": ["B-2/1 B-2/1 B-2/1 B-2/1", "F2/1 F2/1 F2/1 F2/1"] * 3 + ["F2/1 F2/1 F2/1 F2/1", "B-2/4"],
}
QUARTET = {"Trumpet 2": "Tenor", "Horn": "Lead", "Trombone": "Baritone", "Tuba": "Bass"}
TUNE = "Trumpet 1:1-4, Horn:5-7, Trumpet 1:8"
ALL = range(1, 9)


def write_midi(path: Path, parts: dict[str, list[str]], sharps: int = -2) -> Path:
    score = stream.Score()
    for name, bars in parts.items():
        part = stream.Part([instrument.Instrument(name), tempo.MetronomeMark(number=100), key.KeySignature(sharps)])
        part.append(meter.TimeSignature("4/4"))
        for token in " ".join(bars).split():
            pitch, length = token.split("/")
            part.append(note.Rest(quarterLength=float(length)) if pitch == "R" else note.Note(pitch, quarterLength=float(length)))
        score.insert(0, part)
    score.write("midi", path)
    return path


def lint(folder: Path, *changes, quartet=False, sharps=-2, rename=None, reference=None, **options) -> set[str]:
    """Rules that fire after the changes. A change is (part, bar or bars, new content)."""
    parts = {name: list(bars) for name, bars in SCORE.items()}
    for part, bars, content in changes:
        for bar in [bars] if isinstance(bars, int) else bars:
            parts[part][bar - 1] = content
    names = QUARTET if quartet else {name: name for name in SCORE} | (rename or {})
    midi = write_midi(folder / "score.mid", {names[p]: bars for p, bars in parts.items() if p in names}, sharps)
    if quartet:
        issues, _ = barbershop_lint.lint_midi(midi)
    elif reference:
        issues, _ = flex5_lint.lint_midi(midi, write_midi(folder / "reference.mid", {"Tune": reference}), **options)
    else:
        issues, _ = flex5_lint.lint_midi(midi, **{"tune_part": TUNE, **options})
    return {i.rule for i in issues}


REFERENCE = SCORE["Trumpet 1"][:4] + SCORE["Horn"][4:7] + SCORE["Trumpet 1"][7:]
RUN = "C5/.5 D5/.5 C5/.5 B-4/.5 A4/.5 B-4/.5 A4/.5 B-4/.5"
QUARTERS = {"Trumpet 1": "D5", "Trumpet 2": "D4", "Horn": "B-3", "Trombone": "F3", "Tuba": "B-2"}

# rule -> arguments for lint(): changes and options
CASES: dict[str, tuple[list, dict]] = {
    # both linters
    "empty-part": ([("Horn", ALL, "R/4")], {}),
    "final-cadence-root": ([("Tuba", 8, "F2/4")], {}),
    "minor-second-clash": ([("Trumpet 2", 1, "B3/4")], {}),
    # flex5: input
    "part-roles": ([], {"rename": {"Horn": "Trumpet 1b"}}),
    "tune-part": ([], {"tune_part": "Flute"}),
    # flex5: harmony and voice leading
    "low-interval-limit": ([("Trombone", 1, "D3/4"), ("Tuba", 1, "C3/4")], {}),
    "parallel-5ths-8ves": (
        [("Trumpet 2", 5, "D4/2 E-4/2"), ("Trombone", 5, "G3/2 A-3/2"), ("Horn", 5, "R/4"), ("Tuba", 5, "R/4")],
        {},
    ),
    "spacing-hole": ([("Trumpet 2", 1, "B-4/4"), ("Horn", 1, "F3/4")], {}),
    "tendency-resolution": ([("Horn", 3, "D4/4")], {}),
    "chord-completeness": ([(part, 8, f"{pitch}/4") for part, pitch in zip(SCORE, ["B-4", "F4", "B-3", "F3"])], {}),
    "horn-buried": ([("Trumpet 2", 1, "F4/4"), ("Horn", 1, "D4/4"), ("Trombone", 1, "C4/4")], {}),
    "tuba-lowest": ([("Trombone", 1, "F2/4")], {}),
    # flex5: playing
    "brass-friendly-key": ([], {"sharps": 3}),
    "instrument-range": ([("Trumpet 1", 1, "B5/4")], {}),
    "instrument-range-high": ([("Trombone", 1, "G4/4")], {}),
    "flex-safe-range": ([("Trumpet 1", 1, "G5/4")], {"flex_safe": True}),
    "flex-safe-articulation": ([("Trombone", 1, "F3/.25 G3/.25 F3/.25 G3/.25 F3/3")], {"flex_safe": True}),
    "brass-endurance": ([("Trumpet 1", range(1, 7), RUN)], {}),
    "high-register-fatigue": ([("Trumpet 2", range(1, 4), "D5/4")], {}),
    "wide-lip-leap": ([("Trumpet 1", 1, "F4/1 E-5/3")], {}),
    "trombone-slide-jump": ([("Trombone", 1, "B-3/.5 B2/.5 F3/3")], {}),
    "tuba-muddy-run": ([("Tuba", 1, "B-1/.5 A1/.5 B-1/.5 A1/.5 B-1/2")], {}),
    # flex5: tune and texture
    "melody-fidelity": ([("Trumpet 1", 1, "R/4")], {"reference": REFERENCE}),
    "melody-handoff": ([("Trumpet 1", range(5, 8), RUN)], {"reference": SCORE["Trumpet 1"][:4]}),
    "melody-buried": ([("Trumpet 2", range(5, 8), "D4/1 D4/1 D4/1 D4/1")], {}),
    "bass-drop": ([("Tuba", range(3, 5), "R/4")], {}),
    "texture-variety": ([("Trumpet 1", range(5, 8), "F4/4")], {}),
    "rhythmic-variety": (
        [("Trumpet 2", ALL, "D4/4"), ("Horn", range(1, 5), "B-3/4"), ("Trombone", ALL, "D3/4"), ("Tuba", ALL, "B-2/4")],
        {},
    ),
    "harmonic-fullness": ([(part, range(1, 6), "B-3/4") for part in ("Trumpet 2", "Horn", "Trombone")], {}),
    "workload-balance": ([("Trombone", range(2, 9), "R/4")], {}),
    "rhythmic-independence": ([(part, ALL, " ".join([f"{p}/1"] * 4)) for part, p in QUARTERS.items()], {}),
    # barbershop
    "voice-range": ([("Trumpet 2", 1, "F5/4")], {"quartet": True}),
    "melody-span": ([("Horn", 1, "D5/4"), ("Horn", 2, "C3/4")], {"quartet": True}),
    "melodic-leap": ([("Horn", 1, "D5/2 C3/2")], {"quartet": True}),
    "tritone-leap": ([("Trombone", 1, "F3/2 B2/2")], {"quartet": True}),
    "tenor-above-lead": ([("Trumpet 2", 1, "G3/4")], {"quartet": True}),
    "bass-lowest": ([("Tuba", 1, "G3/4")], {"quartet": True}),
    "baritone-below-tenor": ([("Trombone", 1, "E-4/4")], {"quartet": True}),
    "close-spacing": ([("Trumpet 2", 1, "D5/4")], {"quartet": True}),
    "doubled-leading-tone": ([("Trumpet 2", 2, "A3/4")], {"quartet": True}),
    "dom7-ratio": ([("Trombone", ALL, "F3/4")], {"quartet": True}),
}


def fires_without_score(folder: Path) -> dict[str, set[str]]:
    """Rules that need something else than the piece."""
    failed = SimpleNamespace(returncode=1, stdout="", stderr="score.ly:1:1: error: syntax error")
    with patch.object(common, "find_lilypond", lambda: "lilypond"), patch.object(common.subprocess, "run", lambda *a, **k: failed):
        _, compile_issues = common.compile_lilypond(folder / "score.ly", folder)
    three_parts = write_midi(folder / "trio.mid", {"Tenor": ["D4/4"], "Lead": ["B-3/4"], "Bass": ["B-2/4"]})
    no_docs = docs_lint.lint_docs(docs_lint.LINTER_DIR, "const RULES = [\n];")
    return {
        "lilypond-compile": {i.rule for i in compile_issues},
        "part-count": {i.rule for i in barbershop_lint.lint_midi(three_parts)[0]},
        "rule-docs": {i.rule for i in no_docs},
    }


def main() -> int:
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, options in {
            "clean quintet": {"flex_safe": True},
            "clean quintet with reference": {"flex_safe": True, "reference": REFERENCE},
            "clean quartet": {"quartet": True},
        }.items():
            if found := lint(folder, **options):
                failures.append(f"{name} should pass, but got {sorted(found)}")
        results = {rule: lint(folder, *changes, **options) for rule, (changes, options) in CASES.items()}
        results |= fires_without_score(folder)
    failures += [f"{rule} did not fire, got {sorted(found)}" for rule, found in results.items() if rule not in found]
    rules = docs_lint.reported_rules(docs_lint.LINTER_DIR)
    failures += [f"{rule} has no test case" for rule in rules if rule not in results]
    failures += [f"{rule} is tested, but no linter reports it" for rule in results if rule not in rules]

    for failure in failures:
        print(f"FAIL {failure}")
    print(f"{len(results)} rules tested, {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

"""Break a small lead sheet in known ways and check that the right rule fires.

Run: uv run --group audio python linter/test_tune_lint.py
"""

import tune_lint as t

PLAN = {"sections": [{"name": "A1", "chart": "C G7 | C"}, {"name": "A2", "same_as": "A1"}]}
GOOD = r"""
changes = \chordmode {
  c2 g2:7 | % m.1
  c1 | % m.2
  c2 g2:7 | % m.3
  c1 | % m.4
}
melody = {
  \clef "treble"
  \time 4/4
  \tempo "Swing" 4 = 120
  \mark \markup \box "A1"
  e'4 g'4 \tuplet 3/2 { g'8 f'8 d'8 } b4 | % m.1
  c'2. r4 | % m.2
  \bar "||"
  \mark \markup \box "A2"
  e'4 g'4 \tuplet 3/2 { g'8 f'8 d'8 } b4 | % m.3
  c'2. r4 | % m.4
  \bar "|."
}
"""


def rules(text: str) -> set[str]:
    notes, bars, marks = t.read_melody(text)
    chords, chord_bars = t.read_chords(text)
    spans = t.section_bars(PLAN)
    found = (t.lint_bars(bars, "Tune") + t.lint_bars(chord_bars, "Chord line") + t.lint_form(marks, len(bars), spans)
             + t.lint_repeats(notes, PLAN, spans) + t.lint_clashes(notes, chords) + t.lint_open_points(text))
    return {i.rule for i in found}


def main() -> None:
    both = "c'2. r4 | % m.2", "c'2. r4 | % m.4"
    cases = {
        "correct score": (GOOD, set()),
        "bar too short": (GOOD.replace("c'2. r4 | % m.4", "c'2 r4 | % m.4"), {"bar-length", "repeat-differs"}),
        "section in the wrong bar": (GOOD.replace('  \\mark \\markup \\box "A2"\n', "").replace("  c'2. r4 | % m.4", '  \\mark \\markup \\box "A2"\n  c\'2. r4 | % m.4'), {"form"}),
        "A2 not corrected with A1": (GOOD.replace(both[0], "e'2. r4 | % m.2"), {"repeat-differs"}),
        "long F over C": (GOOD.replace(both[0], "f'2. r4 | % m.2").replace(both[1], "f'2. r4 | % m.4"), {"tune-chord-clash"}),
        "next chord arrives early": (GOOD.replace("b4 | % m.1", "c'4 | % m.1").replace("b4 | % m.3", "c'4 | % m.3"), set()),
        "open question left": (GOOD.replace("% m.2", "% m.2, chord unsure: C", 1), {"open-point"}),
    }
    ok = True
    for name, (text, want) in cases.items():
        got = rules(text)
        ok &= got == want
        print("OK  " if got == want else "FAIL", name, sorted(got), "" if got == want else f"expected {sorted(want)}")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()

"""Write a LilyPond skeleton from a section file: form, bar numbers, keys, chords, and an empty melody.

The MIDI plays only the chords, to check them against the recording by ear.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from song_map import CHORD_NAME, parse_chart

LY_NOTE = {"C": "c", "Db": "des", "D": "d", "Eb": "ees", "E": "e", "F": "f", "Gb": "ges", "G": "g", "Ab": "aes",
           "A": "a", "Bb": "bes", "B": "b"}
LY_QUALITY = {"": "", "m": ":m", "7": ":7", "m7": ":m7", "maj7": ":maj7", "dim7": ":dim7", "+": ":aug", "m7b5": ":m7.5-",
              "9sus": ":9sus4", "7+": ":aug7"}


def ly_chord(name: str, length: int) -> str:
    root, quality, low, _ = CHORD_NAME.fullmatch(name).groups()
    return f"{LY_NOTE[root]}{length}{LY_QUALITY[quality]}" + (f"/+{LY_NOTE[low]}" if low else "")


def skeleton(plan: dict) -> str:
    charts = {s["name"]: s.get("chart") for s in plan["sections"]}
    chords, melody, bar, key = [], [], 1, None
    for s in plan["sections"]:
        text = s.get("chart") or charts.get(s.get("same_as"))
        if not text:
            raise SystemExit(f"{s['name']} has no chart")
        bars = parse_chart(text)
        title = f"  % {s['name']}, {len(bars)} bars, {s['start']} in the recording"
        chords.append(f"\n{title}")
        melody += [f"\n{title}", f'  \\mark \\markup \\box "{s["name"]}"']
        if s["center"] != key:
            tonic, mode = s["center"].split()
            melody.append(f"  \\key {LY_NOTE[tonic]} \\{mode}")
            key = s["center"]
        for names in bars:
            unsure = ", chord unsure: " + " ".join(n.rstrip("?") for n in names if n.endswith("?")) if any("?" in n for n in names) else ""
            chords.append("  " + " ".join(ly_chord(n, len(names)) for n in names) + f" | % m.{bar}{unsure}")
            melody.append(f"  R1 | % m.{bar}")
            bar += 1
        melody.append('  \\bar "||"')
    melody[-1] = '  \\bar "|."'
    nl = "\n"
    return f'''\\version "2.26.0"

\\header {{
  title = "{plan['title'].split(' (')[0]}"
  subtitle = "Structure (Concert Pitch)"
  composer = ""
  tagline = ##f
}}

changes = \\chordmode {{{nl.join(chords)}
}}

% Replace the R1 bars with the tune. Pickups go into the bar before the section.
melody = {{
  \\clef "treble"
  \\time 4/4
  \\tempo "{plan['feel']}" 4 = {plan['bpm']}
{nl.join(melody)}
}}

\\score {{
  <<
    \\new ChordNames {{ \\set chordChanges = ##f \\changes }}
    \\new Staff = "Melody" \\new Voice = "melody" \\melody
  >>
  \\layout {{ \\context {{ \\Score \\override BarNumber.break-visibility = ##(#f #t #t) }} }}
}}

\\score {{
  \\new Staff \\with {{ midiInstrument = "acoustic grand" }} {{ \\tempo 4 = {plan['bpm']} \\changes }}
  \\midi {{ }}
}}
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sections", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--force", action="store_true", help="overwrite an existing score, including a melody in it")
    args = ap.parse_args()
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists, use --force to overwrite it")
    args.out.write_text(skeleton(json.loads(args.sections.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

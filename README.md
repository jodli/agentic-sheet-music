# Agentic Sheet Music

Automated music-theory and playability linters for LilyPond arrangements, built so AI agents (and human arrangers) can iterate on sheet music with fast, objective feedback.

## Idea

Arranging music with LLMs breaks down when the model writes notes it cannot hear: trumpets climbing past playable ceilings, muddy seconds in the bass, buried horn solos, or five players locked in block chords for 30 bars.

This repo turns music-theory and orchestration rules into deterministic checks on top of LilyPond and `music21`. Each arrangement compiles to concert-pitch MIDI, gets sliced beat by beat, and is checked against ensemble-specific rules before a musician ever sees the PDF.

## Documentation

A visual, musician-friendly guide to every rule (in English and German) lives in [docs/index.html](docs/index.html) and is published via GitHub Pages:

https://jodli.github.io/agentic-sheet-music/

## Linters

- **`linter/flex5_lint.py`**: Flex-5 brass quintet (`Trumpet 1`, `Trumpet 2`, `Horn`, `Trombone`, `Tuba`), also larger brass groups with `Trumpet 3`, `Horn 2` and `Trombone 2` (roles from part names, or `--roles`). Checks concert-pitch ranges (including `--flex-safe` swap ranges), brass endurance, slide-position traps, low-interval limits, voice leading, melody fidelity/handoffs, harmonic fullness, player workload balance, and accompaniment rhythmic independence.
- **`linter/barbershop_lint.py`**: Barbershop quartet (`TTBB`). Checks BHS vocal ranges, close-harmony spacing, voice crossing, minor-second clashes, melodic leaps, and dominant 7th/9th chord ratio.
- **`linter/docs_lint.py`**: Checks that every rule of the linters has an entry in the docs, in English and German.
- **`linter/song_lint.py`** (proof of concept): Checks a song's section file against the recording: repeats, keys, bar lines, motifs. See [analysis/README.md](analysis/README.md).
- **`linter/tune_lint.py`** (proof of concept): Checks a lead sheet before arranging: bars, form, forgotten corrections in repeats, tune against chords, and optionally every note against a separated voice.
- **`linter/common.py`**: Shared LilyPond compiler wrapper, vertical MIDI slicer, and genre-agnostic counterpoint rules.

## Song map (proof of concept)

`analysis/song_map.py` turns an mp3 into a bar-level map (tempo, chords, keys, repeats, sections) that an agent can read and argue about. [How to try it out](analysis/README.md#try-it-out).

## Usage

Requires Python 3.12+ (managed with `uv`) and [LilyPond](https://lilypond.org/).

```bash
uv sync

# Flex-5 brass quintet (with swap-safe ranges and reference melody check)
uv run python linter/flex5_lint.py -v --flex-safe --reference path/to/melody.ly path/to/quintet.ly

# Without a reference melody: say where the tune is (or let the linter suggest it)
uv run python linter/flex5_lint.py --tune-part "Horn:5-17, Trumpet 1:18-32" path/to/quintet.ly

# How the piece builds: parts, fullness, notes per second, level and bass per section
uv run python linter/flex5_lint.py --energy --sections "1:Intro,5:Verse 1,21:Chorus" path/to/quintet.ly

# Barbershop TTBB quartet
uv run python linter/barbershop_lint.py -v path/to/quartet.ly
```

## Adding a rule

Every rule needs two things, GitHub checks both on every pull request:

1. an entry in `docs/index.html`, in English and German
2. a case in `linter/test_rules.py`: a small change to the test score that triggers the rule

```bash
uv run python linter/docs_lint.py
uv run python linter/test_rules.py
```

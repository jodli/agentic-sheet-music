# Song map (proof of concept)

Goal: give an agent a usable picture of a recording before we arrange it. Where does the chorus start, what does the bridge connect, what changes between chorus 1 and chorus 2.

It is the first of three steps, each one builds on the one before: structure, then melody, then arrangement.

An LLM can't hear the mp3. So the work is split:

1. `song_map.py` turns audio into evidence: tempo grid, bars, chords, keys, loudness, attacks, repeats (in any key, also at half and double speed).
2. The agent reads the evidence and writes its interpretation to a section file, `scores/<song>.json`: section names, what repeats what.
3. `linter/song_lint.py` checks those claims against the audio. A wrong "same as Chorus 1" is an error.
4. You listen to `map.html`, click a section, and correct the JSON.

## Try it out

You need [uv](https://docs.astral.sh/uv/), an mp3, and an agent like Claude Code. [LilyPond](https://lilypond.org/) only for PDFs. Steady tempo and clear sections work best.

**1. Install and check.** The tests use synthetic audio, no song needed.

```bash
uv sync --group audio
uv run --group audio python analysis/test_song_map.py
uv run --group audio python linter/test_tune_lint.py
```

**2. Map your song.** Put the mp3 into `scores/` (ignored by git, so your songs stay private).

```bash
uv run --group audio python analysis/song_map.py scores/song.mp3
```

**3. Let the agent read it.** For example: "Read analysis/README.md and build/song_map/song/map.txt. Work out the form of the song, write it to scores/song.json, and explain it to me." A small section file looks like this, times and chords have to match your recording:

```json
{
  "title": "My song", "feel": "Swing", "bpm": 120,
  "sections": [
    {"name": "Intro", "kind": "hook", "center": "C major", "start": "0:02.0", "chart": "C | G7"},
    {"name": "Verse 1", "kind": "verse", "center": "C major", "start": "0:06.0", "chart": "C Am | F G7 | C Am | F G7?"},
    {"name": "Verse 2", "kind": "verse", "center": "C major", "start": "0:14.0", "same_as": "Verse 1"}
  ]
}
```

**4. Check the claims, then listen.** Fix the JSON until the errors are gone, then open `build/song_map/song/map.html` and click through the sections.

```bash
uv run --group audio python linter/song_lint.py scores/song.json scores/song.mp3
uv run --group audio python analysis/song_map.py scores/song.mp3 --sections scores/song.json
```

**5. Make a lead sheet.** Form and chords are filled in, the `R1` bars are for the tune. Every section needs a `chart` or a `same_as`.

```bash
uv run --group audio python analysis/make_skeleton.py scores/song.json scores/song.ly
uv run --group audio python linter/tune_lint.py scores/song.ly --sections scores/song.json
```

**6. Optional: check the tune against a singer.** The first run downloads PyTorch and a model. `sung.mp3` can be the same recording or another version with its own section file. Only sections with the same name and number of bars are compared.

```bash
uv run analysis/separate.py scores/sung.mp3 build/song_map/sung/stems
uv run --group audio python linter/tune_lint.py scores/song.ly --sections scores/song.json \
  --voice build/song_map/sung/stems/vocals.wav --voice-sections scores/sung.json --voice-audio scores/sung.mp3
```

## Section file

- `sections`: `name`, `kind` (`hook`, `verse`, `chorus`, `bridge`, picks the color), `center` (key label), `start` as `m:ss.s`, `reading` (free text). A section ends where the next one starts.
- `same_as` plus `semitones` (default 0) and `speed` (`half speed`, `double speed`): a claim to check.
- `passages`: part of a section returning somewhere else (`from`, `at`, `beats`, `semitones`), e.g. only the last line.
- `chart`: chords per bar, split by `|`, one or two per bar. `?` marks a chord nobody is sure about. A `same_as` section takes the chart of the original.
- `feel`, `bpm` (top level): tempo mark for the skeleton.
- `tune`: `varied` if a `same_as` section has a different tune on purpose.
- `bar_lines`: times you know to be a beat 1, when the detection gets it wrong.
- `motifs`: a short tune to search for by melody alone. `claimed` lists spots you believe in but the search missed.

## Words, and how they show up in the numbers

- **Half-time feel**: BPM stays, everything lasts twice as long. `attacks_ratio` about 0.5, `chord_length_ratio` about 2. If the tune is the same, `best_fit` says "half speed".
- **Half tempo**: the BPM itself drops by half. Can't be measured yet, the grid expects one tempo that may wander by a few percent.
- **Swing**: the second eighth comes late. `offbeat` is about 0.67 of the beat, straight is 0.50.
- **Turnaround**: short chord loop at the end of a section that leads back to its start.
- **Breakdown**: instruments drop out. Loudness and attacks fall, chords can stay the same.
- **Breakdown into half-time**: both together.
- **Lift**: same material moved up, `semitones` above 0.

## Structure skeleton

`make_skeleton.py` turns the section file into a LilyPond score with form, bar numbers, keys, chords and an empty melody. It does not overwrite an existing score without `--force`. The MIDI plays only the chords, good for checking them against the recording by ear.

## Linter rules

Both report like the other linters and exit with 1 on errors.

`linter/song_lint.py` checks the section file against the recording:

| Rule | Level | Fires when |
|---|---|---|
| `section-order`, `duplicate-section`, `section-kind`, `unknown-reference` | ERROR | the section file contradicts itself |
| `off-beat-time` | ERROR | a time falls between two beats |
| `beat-unclear` | ERROR | the beat can't be found reliably, so nothing else counts |
| `repeat-claim`, `passage-claim` | ERROR | a claimed repeat is no better than chance |
| `chart-syntax`, `chart-length` | ERROR | the chart can't be read or has the wrong number of bars |
| `chord-claim` | WARN | a chord fits the notes worse than the same chord in two other positions |
| `chart-shift` | ERROR | the chart fits better a beat or two away, so the bar lines are off |
| `unlinked-repeat` | WARN | a strong repeat is not mentioned |
| `motif-claim`, `key-claim` | WARN | weak evidence for a motif spot or a key |
| `section-off-bar`, `odd-bar` | WARN | bar lines to check by ear |

`linter/tune_lint.py` checks the lead sheet (`melody` and `changes` in the `.ly`) before arranging. The last two rules need a separated voice:

| Rule | Level | Fires when |
|---|---|---|
| `unreadable`, `bar-length` | ERROR | the score can't be read or a bar doesn't add up |
| `form` | ERROR | sections or bar count differ from the section file |
| `repeat-differs` | WARN | A2 differs from A1, usually a forgotten correction |
| `tune-chord-clash` | WARN | an exposed note rubs a semitone above a chord tone |
| `open-point` | WARN | the score still has bars marked as unsure |
| `tune-shift` | WARN | a phrase fits the voice better half a beat or a beat away |
| `note-not-sung` | WARN | the voice is on another pitch, or silent |

Tested on one song against corrections made by ear: `tune-shift` finds 10 of 11 phrases moved by a beat, without false alarms. For wrong notes the rules found 4 of 7 bars, and 8 notes stay flagged that are fine. So they point to places to listen to, they don't replace listening. The thresholds come from that song too.

## What we learned

1. **Ask for the right recording.** One singer gives a usable tune, an ensemble doesn't. In the band version two passes of the same tune agreed on 4% of the notes, in the sung version on 40%.
2. **Separate first, then analyse.** Bass alone gives the root, the band without voice and drums gives the chord. The chord we settled on was in the top 3 of 132 candidates for 73 of 87 chords.
3. **Repeats are the best check.** Same music twice means averaging, and a way to measure confidence without knowing the answer.
4. **Two recordings catch what one hides.** The original's bar lines were a beat early, only the comparison showed it.
5. **Don't mix sources by accident.** Tune from one version and chords from another clash where the arranger changed the harmony.
6. **Fix the order:** form, bar lines, tune by ear, chords, clash check, arrangement. An early mistake ends up in every part.
7. **The ear decides.** Pitch tracking is unsure about slides, blue notes and flat singing. Short clips (voice, version 1, version 2) made corrections quick and precise.
8. **Test against known answers.** A melody we already had as a score, and corrections by ear, showed mistakes that looked plausible in the numbers.

## Limits

- Steady tempo only. Slow drift is followed (tested on synthetic audio), a ritardando or half tempo is not.
- Section starts and the exact place of 2/4 bars need a person or an agent, see `bar_lines`.
- Chord types beyond the triad are a reading. `chord-claim` checks root, bass and basic shape.
- The key estimate per section confuses neighbouring keys.
- Nobody knows who plays what. Brass instruments can't be separated from each other.
- Writing the tune and the chart from the separated tracks was done by an agent with throwaway scripts. Only the separation and the checks are tools so far.

## Ideas for the production version

- a tool that turns the separated voice and bass into a first tune and chart
- listening clips for every flagged bar
- arrangement rules: loudness and density follow the map, cuts are listed on purpose, a section marked half-time really has half the attacks

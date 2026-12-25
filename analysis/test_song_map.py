"""Check the analysis on a synthetic song whose form is known, including a half-time section.

A second version of the song is swung and played without a click, to check the beat follower.

Run: uv run --group audio python analysis/test_song_map.py
"""

import numpy as np

import song_map as sm

BPM = 96
BEAT = 60 / BPM
START = 1.0
# (chord root, minor?, melody pitches as quarter notes)
VERSE = [(48, 0, (64, 67, 72, 67)), (45, 1, (69, 64, 60, 64)), (41, 0, (65, 69, 72, 69)), (43, 0, (67, 71, 74, 71))] * 2
OTHER = [(45, 1, (72, 71, 69, 64)), (40, 1, (67, 64, 71, 67)), (41, 0, (69, 65, 60, 65)), (48, 0, (64, 60, 67, 64))]


def tone(midi: int, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * sm.SR)) / sm.SR
    f = 440 * 2 ** ((midi - 69) / 12)
    wave = sum(0.6 ** (h - 1) * np.sin(2 * np.pi * f * h * t) for h in range(1, 9) if f * h < sm.SR * 0.45)
    fade = np.minimum(1, np.minimum(t / 0.015, (seconds - t) / 0.04))
    return wave * np.clip(fade, 0, 1)


def beat_time(beat: float, wander: float = 0.0) -> float:
    """Players without a click: up to `wander` beats early or late, over long arcs."""
    return START + (beat + wander * np.sin(2 * np.pi * beat / 80)) * BEAT


def render(wander: float = 0.0, swing: bool = False) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    form = [("verse", VERSE, 0, 1, 0.5), ("chorus", OTHER * 2, 0, 1, 0.8), ("half-time verse", VERSE, 0, 2, 0.4),
            ("verse up 3", VERSE, 3, 1, 1.0)]
    total = sum(len(bars) * 4 * slow for _, bars, _, slow, _ in form)
    y = np.zeros(int((START + total * BEAT + 1) * sm.SR))
    beat, spans = 0, {}
    for name, bars, shift, slow, gain in form:
        first = beat
        for root, minor, melody in bars:
            chord = [root, root + 7 + 12, root + (15 if minor else 16)]
            for midi, at, dur in [(c, 0, 4 * slow) for c in chord] + [(p, i * slow, slow) for i, p in enumerate(melody)]:
                x = tone(midi + shift, dur * BEAT * 0.96)
                k = int(beat_time(beat + at, wander) * sm.SR)
                y[k: k + len(x)] += gain * x
            for i in range(4 * slow if swing else 0):
                x = tone(root + 24 + shift, 0.3 * BEAT)
                k = int(beat_time(beat + i + 2 / 3, wander) * sm.SR)
                y[k: k + len(x)] += 0.5 * gain * x
            beat += 4 * slow
        spans[name] = (first, beat)
    return (y / abs(y).max() * 0.8).astype(np.float32), spans


def main() -> None:
    y, spans = render()
    song = sm.analyze(y)
    m = sm.Matcher(song.notes)
    offset = int(np.abs(song.grid.beats - START).argmin())
    at = {k: (a + offset, min(b + offset, song.n_beats)) for k, (a, b) in spans.items()}
    same = sm.compare(song, m, at["verse"], at["verse up 3"])
    half = sm.compare(song, m, at["verse"], at["half-time verse"])
    other = sm.compare(song, m, at["verse"], at["chorus"])
    checks = {
        f"tempo {song.grid.bpm:.2f}": abs(song.grid.bpm - BPM) < 0.2,
        f"beat phase off by {abs(song.time(offset) - START) * 1000:.0f} ms": abs(song.time(offset) - START) < 0.08,
        "every section starts on a bar line": all(a in song.bars for a, _ in at.values()),
        f"keys {[sm.describe(song, *at[k])['key'] for k in ('verse', 'verse up 3')]}":
            [sm.describe(song, *at[k])["key"] for k in ("verse", "verse up 3")] == ["C major", "Eb major"],
        f"first chords {song.chords[at['verse'][0]:at['verse'][0] + 16:4]}":
            song.chords[at["verse"][0]: at["verse"][0] + 16: 4] == ["C", "Am", "F", "G"],
        f"transposed verse {same}": same["best_fit"] == "same speed" and same["semitones"] == 3
            and same["similarity"] > same["chance_level"],
        f"half-time verse {half}": half["best_fit"] == "half speed" and half["semitones"] == 0
            and half["similarity"] > 0.8 and 0.4 < half["attacks_ratio"] < 0.65 and 1.6 < half["chord_length_ratio"] < 2.4,
        f"chorus is not the verse {other}": other["similarity"] < 0.6,
    }
    y, spans = render(wander=0.4, swing=True)
    grid = sm.fit_grid(y)
    truth = np.array([beat_time(b, 0.4) for b in range(max(b for _, b in spans.values()))])
    error = np.array([np.abs(grid.beats - t).min() for t in truth]) / BEAT
    checks[f"swing heard, offbeat at {grid.offbeat:.2f}"] = 0.6 < grid.offbeat < 0.72
    checks[f"follows a wandering tempo, off by {np.median(error):.2f} beats, worst {error.max():.2f}"] = error.max() < 0.2

    for text, ok in checks.items():
        print("OK  " if ok else "FAIL", text)
    raise SystemExit(not all(checks.values()))


if __name__ == "__main__":
    main()

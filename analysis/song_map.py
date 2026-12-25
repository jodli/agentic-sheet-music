"""Turn a recording into a bar-level map an agent can read: grid, chords, keys, repeats, feel.

Signal processing delivers evidence only. Names like "chorus" are an interpretation and live in
a separate sections file (--sections), whose claims are checked against the evidence.

POC limits: one tempo per file (slow drift is followed), base meter 4/4 or 3/4, pitched ensembles.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from scipy.optimize import nnls

SR = 22050
HOP = 256
BINS_PER_OCTAVE = 36
CQT_FMIN = librosa.midi_to_hz(28 - 1 / 3)  # a third of a semitone below E1, so notes sit on bin centers
PITCHES = np.arange(29, 87)
SLOTS = 4  # 16ths per beat
BASS_WEIGHT = 0.4  # bass attack against harmony change when looking for beat 1
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
# Krumhansl-Kessler key profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Song:
    duration: float
    grid: Grid
    notes: np.ndarray  # pitch x 16th-slot activation
    attacks: np.ndarray  # bool per 16th-slot
    loudness: np.ndarray  # dB rel. to peak, per beat
    bars: list[int]  # first beat of each bar, plus the end beat
    chords: list[str]  # per beat
    low: np.ndarray  # bass attack per beat

    @property
    def n_beats(self) -> int:
        return self.notes.shape[1] // SLOTS

    def time(self, beat: float) -> float:
        return float(np.interp(beat, np.arange(len(self.grid.beats)), self.grid.beats))

    def bar_of(self, beat: int) -> int:
        """1-based bar number."""
        return int(np.searchsorted(self.bars, beat, side="right"))

    def span(self, first_bar: int, last_bar: int) -> tuple[int, int]:
        return self.bars[first_bar - 1], self.bars[last_bar]


# --- grid -------------------------------------------------------------------


@dataclass
class Grid:
    beats: np.ndarray  # time of every beat, from before the first sound to after the last
    bpm: float
    offbeat: float  # where the second eighth falls inside a beat: 0.5 straight, 0.67 swing
    agreement: float  # share of windows whose own beat sits where the grid says
    drift: float  # how far the players move away from a fixed click, in beats

    def slots(self) -> np.ndarray:
        """Edges of the 16th slots. In swing the second eighth starts late, so the slots bend with it."""
        inside = np.array([0, self.offbeat / 2, self.offbeat, (1 + self.offbeat) / 2])
        gaps = np.diff(self.beats)
        return np.append((self.beats[:-1, None] + gaps[:, None] * inside).ravel(), self.beats[-1])


def onset_envelope(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=128, n_fft=1024, lag=2, max_size=3)
    return env, np.arange(len(env)) * 128 / SR


def fit_grid(y: np.ndarray) -> Grid:
    env, t = onset_envelope(y)
    env = np.minimum(env, np.percentile(env, 99.5))  # one loud entry must not outvote the pulse

    def pulse(e: np.ndarray, tt: np.ndarray, bpm: float) -> float:
        # 3 is the triplet pulse: in swing it carries more than the straight eighths
        return sum(abs((e * np.exp(-2j * np.pi * tt * bpm / 60 * d)).sum()) for d in (1, 2, 3, 4))

    coarse, votes = np.arange(60, 140, 0.25), np.zeros(320)
    for start in np.arange(0, t[-1] - 10, 5):
        m = (t >= start) & (t < start + 10)
        e = env[m][::4] - env[m].mean()
        if e.std() > 1e-6:
            votes += np.array([pulse(e, t[m][::4], b) for b in coarse]) / (e.std() * len(e))
    rough, e = coarse[votes.argmax()], env - env.mean()
    fine = np.arange(rough - 0.6, rough + 0.6, 0.005)
    bpm = float(fine[np.argmax([pulse(e[::4], t[::4], b) for b in fine])])

    # Fold short windows onto one beat. The strongest pair of spikes is beat and offbeat.
    # Each window is tried at several speeds, so players may push and pull around the tempo.
    bins, hop, speeds = 48, 2.0, np.arange(-12, 13)
    centers = np.arange(0, t[-1], hop)

    def folds(c: float) -> np.ndarray:
        m = np.abs(t - c) < 4
        if env[m].max(initial=0) < 1e-3:
            return np.zeros((len(speeds), bins))
        out = []
        for v in speeds:
            pos = t[m] * bpm / 60 - (t[m] - c) / hop * v / bins
            k = ((pos % 1) * bins).astype(int)
            f = np.bincount(k, env[m], bins) / np.maximum(np.bincount(k, minlength=bins), 1)
            out.append(f / (f.mean() + 1e-9) - 1)
        f = np.array(out)
        return (np.roll(f, 1, axis=1) + f + np.roll(f, -1, axis=1)) / 3

    local = np.array([folds(c) for c in centers])  # window x speed x phase

    def fit(offbeat: float) -> np.ndarray:
        return local + 0.6 * np.roll(local, -round(offbeat * bins), axis=2)

    offbeat = max((0.5, 0.625, 2 / 3, 0.71), key=lambda o: fit(o).max(axis=(1, 2)).sum())
    score = fit(offbeat)

    # Best path through phase and speed: changing speed costs, being off the main tempo costs a little
    speed_change = 0.5 * np.abs(np.subtract.outer(speeds, speeds))
    best, back = score[0].copy(), []
    for row in score[1:]:
        # arriving at speed v and phase p means the last window had phase p - v
        came = np.array([[np.roll(best[u], v) for u in range(len(speeds))] for v in speeds]) - speed_change[:, :, None]
        back.append(came.argmax(axis=1))
        best = came.max(axis=1) + row - 0.01 * speeds[:, None] ** 2
    v, q = np.unravel_index(best.argmax(), best.shape)
    chosen = [(int(v), int(q))]
    for ptr in reversed(back):
        u = int(ptr[v, q])
        v, q = u, (q - speeds[v]) % bins
        chosen.append((int(v), int(q)))
    chosen.reverse()
    moves = [speeds[v] for v, _ in chosen[1:]]
    shift = (chosen[0][1] + np.concatenate([[0], np.cumsum(moves)])) / bins  # phase of the beat, unwrapped
    shift = np.convolve(np.pad(shift, 1, mode="edge"), np.ones(3) / 3, mode="valid")

    voiced = local.max(axis=(1, 2)) > 0
    still = score[:, len(speeds) // 2]
    away = (still.argmax(axis=1) / bins - shift + 0.5) % 1 - 0.5
    n = np.arange(-int(np.abs(shift).max()) - 2, int(t[-1] * bpm / 60) + int(np.abs(shift).max()) + 3)
    clicks = t * bpm / 60 - np.interp(t, centers, shift + 0.5 / bins)  # beat count at every frame
    beats = np.interp(n, clicks, t, left=np.nan, right=np.nan)
    beats = beats[~np.isnan(beats)]
    # carry the beat past both ends of the file
    first, last = beats[1] - beats[0], beats[-1] - beats[-2]
    beats = np.concatenate([[beats[0] - first], beats, [beats[-1] + last]])
    mean_bpm = 60 / float(np.median(np.diff(beats)))
    return Grid(beats, mean_bpm, float(offbeat), float((np.abs(away) < 0.12)[voiced].mean()), float(np.ptp(shift[voiced])))


# --- notes ------------------------------------------------------------------


def _cqt(y: np.ndarray) -> np.ndarray:
    # filter_scale < 1: the default window is a whole beat long in the bass, short notes would smear
    return np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=CQT_FMIN, n_bins=BINS_PER_OCTAVE * 7,
                              bins_per_octave=BINS_PER_OCTAVE, filter_scale=0.6))


def _templates() -> tuple[np.ndarray, np.ndarray]:
    """Tones per pitch, through the same CQT as the recording. Returns (spectra, pitch index).

    Low brass has a weak fundamental and strong overtones, so low pitches get a second, brighter
    tone. Without it the 5th harmonic of the tuba turns minor chords into major ones.
    """
    tt = np.arange(SR) / SR
    cols, owner = [], []
    for i, p in enumerate(PITCHES):
        f = librosa.midi_to_hz(p)
        for decay in (0.75, 1.15) if p <= 55 else (0.75,):
            tone = sum(decay ** (h - 1) * np.sin(2 * np.pi * f * h * tt + h * h)
                       for h in range(1, 13 if decay < 1 else 9) if f * h < SR * 0.45)
            v = np.median(_cqt(tone)[:, 30:60], axis=1)
            cols.append(v / np.linalg.norm(v))
            owner.append(i)
    return np.array(cols).T, np.array(owner)


def transcribe(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Explain each 16th-slot spectrum as a sum of tones. Octave ghosts are expected."""
    spec, (tmpl, owner) = _cqt(y), _templates()
    out = np.zeros((len(PITCHES), len(edges) - 1))
    for k in range(out.shape[1]):
        # skip the attack noise at the start of the slot
        a, b = max(0.0, edges[k] + 0.03), max(0.0, edges[k + 1] - 0.01)
        frames = spec[:, int(np.ceil(a * SR / HOP)): max(int(b * SR / HOP), int(np.ceil(a * SR / HOP)) + 1)]
        if frames.size:
            np.add.at(out[:, k], owner, nnls(tmpl, np.median(frames, axis=1))[0])
    return out


def find_attacks(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    env, t = onset_envelope(y)
    size = np.diff(edges)
    lo = np.searchsorted(t, edges[:-1] - 0.35 * size)
    hi = np.searchsorted(t, edges[:-1] + 0.5 * size)
    peak = np.array([env[a: b + 1].max(initial=0) for a, b in zip(lo, hi)])
    level = np.array([np.median(peak[max(0, k - 32): k + 33]) for k in range(len(peak))])
    return peak > np.maximum(1.5 * level, 0.15 * np.percentile(peak, 98))


def bass_attacks(y: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """How hard bass and kick hit on each beat, 1 = average. In most styles they mark 1 and 3."""
    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=128))
    freq, t = librosa.fft_frequencies(sr=SR, n_fft=1024), np.arange(spec.shape[1]) * 128 / SR
    rise = np.maximum(0, np.diff(np.log1p(spec[(freq >= 30) & (freq < 300)]).sum(axis=0), prepend=0))
    hit = np.array([rise[(t >= b - 0.06) & (t < b + 0.07)].max(initial=0) for b in beats[:-1]])
    return np.minimum(hit / (hit.mean() + 1e-9), 3)


# --- harmony ----------------------------------------------------------------


def beat_features(notes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pitch-class profiles per beat: all notes, bass, melody register."""
    n = notes.shape[1] // SLOTS
    per_beat = notes[:, : n * SLOTS].reshape(len(PITCHES), n, SLOTS).mean(axis=2)
    full, bass, mel = np.zeros((12, n)), np.zeros((12, n)), np.zeros((12, n))
    for i, p in enumerate(PITCHES):
        full[p % 12] += per_beat[i] ** 0.5
        if 60 <= p <= 76:
            mel[p % 12] += per_beat[i]
    for b in range(n):
        col = per_beat[:, b]
        # lowest clear note; the semitone neighbours of a loud low note are leakage
        peaks = [i for i in range(len(col)) if col[i] > 0.15 * col.max() and col[i] == col[max(0, i - 1): i + 2].max()]
        if peaks:
            bass[PITCHES[peaks[0]] % 12, b] = col[peaks[0]]
    return full, bass, mel


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=0, keepdims=True) + 1e-9)


CHORDS = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11),
          "dim7": (0, 3, 6, 9), "+": (0, 4, 8)}


def find_chords(full: np.ndarray, bass: np.ndarray, silent: np.ndarray, bars: list[int]) -> list[str]:
    labels, tmpl, tones = [], [], []
    for root in range(12):
        for suffix, ivs in CHORDS.items():
            v = np.zeros(12)
            v[[(root + i) % 12 for i in ivs]] = 1
            v[root] = 1.15
            labels.append((root, suffix))
            tmpl.append(v / np.linalg.norm(v))
            tones.append(v > 0)
    low = bass / (bass.sum(axis=0, keepdims=True) + 1e-9)
    score = np.array(tmpl) @ _unit(full) + 0.15 * low[[r for r, _ in labels]] + 0.1 * np.array(tones, float) @ low
    # a colour has to earn its place against the plain triad
    score -= np.array([{"": 0, "m": 0, "7": 0.02, "m7": 0.03, "maj7": 0.05, "dim7": 0.04, "+": 0.05}[q] for _, q in labels])[:, None]
    # Viterbi: chords change on beat 1, often on 3, rarely elsewhere
    cost = np.full(score.shape[1] + 1, 0.3)
    for a, b in zip(bars, bars[1:]):
        cost[a: b: 2] = 0.12
        cost[a] = 0.08
    best, back = score[:, 0].copy(), []
    for b in range(1, score.shape[1]):
        stay, jump = best, best.max() - cost[b]
        back.append(np.where(stay >= jump, np.arange(len(best)), best.argmax()))
        best = np.maximum(stay, jump) + score[:, b]
    path = [int(best.argmax())]
    for ptr in reversed(back):
        path.append(int(ptr[path[-1]]))
    path.reverse()
    out, start = [], 0
    for b in range(1, len(path) + 1):
        if b < len(path) and path[b] == path[start]:
            continue
        root, suffix = labels[path[start]]
        # one bass note per chord, a walking bass is not a new inversion on every beat
        lowest = int(bass[:, start: min(b, start + 2)].sum(axis=1).argmax())
        slash = f"/{NAMES[lowest]}" if lowest != root and tones[path[start]][lowest] and suffix not in ("dim7", "+") else ""
        out += [NAMES[root] + suffix + slash] * (b - start)
        start = b
    return ["-" if q else c for c, q in zip(out, silent)]


# A written chart may use richer chords than the detector guesses on its own
CHART_CHORDS = {**CHORDS, "m7b5": (0, 3, 6, 10), "9sus": (0, 2, 5, 7, 10), "7+": (0, 4, 8, 10)}
CHORD_NAME = re.compile(r"([A-G]b?)(m7b5|maj7|9sus|dim7|m7|7\+|m|7|\+|)(?:/([A-G]b?))?(\??)")


def parse_chart(text: str) -> list[list[str]]:
    """Bars split by |, one or two chords per bar. A trailing ? marks a chord nobody is sure about."""
    bars = [bar.split() for bar in text.split("|")]
    for bar in bars:
        if len(bar) not in (1, 2):
            raise ValueError(f"'{' '.join(bar)}' needs one or two chords per bar")
        for name in bar:
            if not CHORD_NAME.fullmatch(name):
                raise ValueError(f"can't read chord '{name}'")
    return bars


def chord_rank(name: str, full: np.ndarray, bass: np.ndarray) -> int:
    """1 = fits the notes better than the same chord in the 11 other positions. Says little about sus or 7."""
    root, quality, low, _ = CHORD_NAME.fullmatch(name).groups()
    r = NAMES.index(root)
    gap = (NAMES.index(low) - r) % 12 if low else 0
    shape = np.zeros(12)
    shape[list(CHART_CHORDS[quality])] = 1
    notes, floor = full / (np.linalg.norm(full) + 1e-9), bass / (bass.sum() + 1e-9)
    fit = [np.roll(shape, k) @ notes / np.linalg.norm(shape) + 0.35 * floor[(k + gap) % 12] for k in range(12)]
    return 1 + sum(x > fit[r] for x in fit)


def check_chart(song: Song, sections: list[dict]) -> list[dict]:
    full, bass, _ = beat_features(song.notes)
    out = []
    for s in sections:
        if "chart" not in s:
            continue
        group = [s] + [t for t in sections if t.get("same_as") == s["name"] and "chart" not in t]
        lines = [[b for b in song.bars if t["start_beat"] <= b < t["end_beat"]] for t in group]
        for i, chords in enumerate(parse_chart(s["chart"])):
            for j, name in enumerate(chords):
                size = 4 // len(chords)
                at = [(line[i] + j * size, t.get("semitones", 0) if t is not s else 0)
                      for line, t in zip(lines, group) if i < len(line)]
                f, b = (sum(np.roll(_unit(x[:, a: a + size]).sum(axis=1), -k) for a, k in at) for x in (full, bass))
                if at and np.any(f):
                    out.append({"section": s["name"], "bar_in_section": i + 1, "half": j + 1, "chord": name.rstrip("?"),
                                "unsure": name.endswith("?"), "rank": chord_rank(name, f, b), "time": clock(song.time(at[0][0]))})
    return out


def chart_shift(song: Song, section: dict, sections: list[dict], reach: int = 2) -> dict:
    """Does the chart fit better a beat earlier or later? Then the bar lines are off, not the chords."""
    full, bass, _ = beat_features(song.notes)
    full, bass = _unit(full), _unit(bass)
    chart = parse_chart(section["chart"])
    group = [section] + [t for t in sections if t.get("same_as") == section["name"] and "chart" not in t]
    placed = [(bar, chords, t.get("semitones", 0) if t is not section else 0) for t in group
              for bar, chords in zip([b for b in song.bars if t["start_beat"] <= b < t["end_beat"]], chart)]
    fits = {}
    for shift in range(-reach, reach + 1):
        parts = []
        for bar, chords, up in placed:
            for j, name in enumerate(chords):
                root, quality, low, _ = CHORD_NAME.fullmatch(name).groups()
                shape = np.zeros(12)
                shape[[(NAMES.index(root) + up + i) % 12 for i in CHART_CHORDS[quality]]] = 1
                size = 4 // len(chords)
                a = max(0, bar + shift + j * size)
                if a + size <= song.n_beats:
                    parts.append(float((shape / np.linalg.norm(shape) @ full[:, a: a + size]).mean()
                                       + 0.35 * bass[(NAMES.index(low or root) + up) % 12, a: a + size].mean()))
        fits[shift] = float(np.mean(parts))
    best = max(fits, key=fits.get)
    return {"section": section["name"], "best_shift": best, "gain": round(fits[best] - fits[0], 3)}


def rank_keys(full: np.ndarray) -> list[tuple[float, str]]:
    hist = full.sum(axis=1)
    if hist.sum() == 0:
        return []
    return sorted(((float(np.corrcoef(np.roll(prof, r), hist)[0, 1]), f"{NAMES[r]} {mode}")
                   for r in range(12) for prof, mode in ((MAJOR, "major"), (MINOR, "minor"))), reverse=True)


def find_key(full: np.ndarray) -> tuple[str, float]:
    """Best key and its lead over the runner-up (small lead = ambiguous)."""
    ranked = rank_keys(full)
    return (ranked[0][1], ranked[0][0] - ranked[1][0]) if ranked else ("-", 0.0)


def find_bars(full: np.ndarray, bass: np.ndarray, attacks: np.ndarray, silent: np.ndarray,
              low: np.ndarray, hint: np.ndarray | float = 0.0) -> list[int]:
    """Place bar lines where harmony moves. Off-size bars are allowed but cost something."""
    n = full.shape[1]
    f = np.vstack([_unit(full), _unit(bass)])
    change = np.zeros(n + 1)
    change[1:n] = 1 - (f[:, 1:] * f[:, :-1]).sum(axis=0) / 2
    change[1:n] += 0.3 * attacks[SLOTS: n * SLOTS: SLOTS]
    change[1:n] += BASS_WEIGHT * low[1:n]
    change[1:n][silent[1:]] = 0
    change -= change.mean()
    change += hint
    best_total, best_bars = -np.inf, [0, n]
    for meter in (4, 3):
        costs = {meter: 0.0, 2: 1.2, meter + 2: 1.4, meter + 1: 2.2, meter - 1: 2.2}
        score, prev = np.full(n + 1, -np.inf), np.zeros(n + 1, int)
        score[: meter] = 0
        for b in range(1, n + 1):
            for size, cost in costs.items():
                cost = 0.0 if b == n and size <= meter else cost  # the last bar may be cut short
                if b >= size and score[b - size] - cost + change[b] > score[b]:
                    score[b], prev[b] = score[b - size] - cost + change[b], b - size
        bars, b = [n], n
        while prev[b] < b and b >= 2 and score[b] != 0:
            b = int(prev[b])
            bars.append(b)
        total = score[n] / len(bars)
        if total > best_total:
            best_total, best_bars = total, bars[::-1]
    return best_bars


def parallel_hint(m: Matcher, bars: list[int], window: int = 8, floor: float = 0.7,
                  weight: float = 1.0) -> np.ndarray:
    """A returning passage has its bar lines in the same places. Vote from each beat's look-alikes."""
    is_bar = np.zeros(m.n + 1)
    is_bar[bars] = 1
    sim = m.windowed(window)
    k = len(sim)
    far = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) >= window
    hint = np.zeros(m.n + 1)
    hint[:k] = weight * (np.maximum(sim - floor, 0) * far) @ (is_bar[:k] - 0.25)
    return hint


def place_bars(notes: np.ndarray, attacks: np.ndarray, silent: np.ndarray, low: np.ndarray,
               anchors: tuple[int, ...] = ()) -> list[int]:
    """Bar lines from harmony and repeats. Anchors are beats an agent or a person knows to be a beat 1."""
    full, bass, _ = beat_features(notes)
    fixed = np.zeros(full.shape[1] + 1)
    fixed[list(anchors)] = 20
    bars, matcher = find_bars(full, bass, attacks, silent, low, fixed), Matcher(notes)
    for _ in range(3):
        bars = find_bars(full, bass, attacks, silent, low, fixed + parallel_hint(matcher, bars))
    return bars


# --- comparing passages -----------------------------------------------------


class Matcher:
    """Compare passages in any transposition and at normal, double or half speed."""

    def __init__(self, notes: np.ndarray):
        feats = beat_features(notes)
        # Centering removes what all beats in a key share, otherwise everything looks alike
        cent = [_unit(_unit(x) - _unit(x).mean(axis=0, keepdims=True)) for x in feats]
        self.shifted = [np.vstack([np.roll(c, s, axis=0) for c in cent]) / 3**0.5 for s in range(12)]
        self.n = notes.shape[1] // SLOTS

        self.sim = np.array([x.T @ self.shifted[0] for x in self.shifted])  # semitones x from x to

    def windowed(self, window: int) -> np.ndarray:
        """Best similarity over all transpositions of the passages starting at (from, to)."""
        k = self.n - window + 1
        return sum(self.sim[:, i: i + k, i: i + k] for i in range(window)).max(axis=0) / window

    def score(self, a: int, length: int, b: int, semis: int, stretch: float = 1.0) -> float:
        i = np.arange(length)
        j = (b + np.floor(i * stretch)).astype(int)
        ok = j < self.n
        return float(self.sim[semis, a + i[ok], j[ok]].sum() / length)

    def best(self, a: tuple[int, int], b: tuple[int, int], stretch: float = 1.0) -> tuple[float, int]:
        """Best (similarity, semitones up) of passage a found again at the start of b."""
        length = int(min(a[1] - a[0], (b[1] - b[0]) / stretch))
        return max((self.score(a[0], length, b[0], s, stretch), s) for s in range(12))


def find_repeats(m: Matcher, song: Song, window: int = 16, limit: int = 12) -> list[dict]:
    """Strongest returns of a passage, possibly transposed. Reported with how far they stick out."""
    box = np.ones(window) / window
    lags = range(window // 2, m.n - window)
    curves = {(s, lag): np.convolve(np.diagonal(m.sim[s], lag), box, mode="valid") for s in range(12) for lag in lags}
    everything = np.concatenate(list(curves.values()))
    mean, sd = everything.mean(), everything.std()
    peaks = sorted(((c[i], int(i), lag, s) for (s, lag), c in curves.items() for i in [int(c.argmax())]), reverse=True)
    kept: list[dict] = []
    for v, i, lag, s in peaks:
        # grow while the neighbouring window still sticks out
        c, lo, hi = curves[s, lag], i, i
        while lo > 0 and c[lo - 1] > mean + 3 * sd:
            lo -= 1
        while hi < len(c) - 1 and c[hi + 1] > mean + 3 * sd:
            hi += 1
        if v < mean + 3.5 * sd or len(kept) == limit:
            break
        if all(abs(lo - k["from"]) + abs(lo + lag - k["to"]) > window for k in kept):
            sim = np.diagonal(m.sim[s], lag)[lo: hi + window]
            kept.append({"from": lo, "to": lo + lag, "beats": hi - lo + window, "semitones": s,
                         "similarity": round(float(sim.mean()), 2), "sigmas": round(float((v - mean) / sd), 1)})
    for k in kept:
        k["from_bar"], k["to_bar"] = song.bar_of(k["from"]), song.bar_of(k["to"])
        k["from_time"], k["to_time"] = clock(song.time(k["from"])), clock(song.time(k["to"]))
    return kept


# --- describing passages ----------------------------------------------------


def describe(song: Song, start: int, end: int) -> dict:
    full, _, _ = beat_features(song.notes)
    key, margin = find_key(full[:, start:end])
    chords = song.chords[start:end]
    sounding = [c for c in chords if c != "-"]
    changes = sum(a != b for a, b in zip(sounding, sounding[1:]))
    seg = song.notes[:, start * SLOTS: end * SLOTS]
    strong = seg > np.maximum(0.35 * seg.max(axis=0, keepdims=True), 0.02 * song.notes.max())
    used = np.where(strong.mean(axis=1) > 0.03)[0]
    bar_starts = [b for b in song.bars if start <= b < end]
    return {
        "time": f"{clock(song.time(start))}-{clock(song.time(end))}",
        "beats": end - start,
        "bars": len(bar_starts),
        "key": key,
        "key_margin": round(margin, 2),
        "loudness_db": round(float(np.median(song.loudness[start:end])), 1),
        "attacks_per_beat": round(float(song.attacks[start * SLOTS: end * SLOTS].sum() / (end - start)), 2),
        "beats_per_chord": round(len(sounding) / (changes + 1), 1),
        "range": f"{note(PITCHES[used[0]])}-{note(PITCHES[used[-1]])}" if len(used) else "-",
        "silent_beats": chords.count("-"),
    }


def note(midi: int) -> str:
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def clock(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def analyze(y: np.ndarray) -> Song:
    grid = fit_grid(y)
    pitched = librosa.effects.harmonic(y)  # drums are noise to the note finder
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    active = np.where(rms > 0.01 * rms.max())[0] * HOP / SR

    def trim(beats: np.ndarray) -> np.ndarray:
        keep = (beats > active[0] - 60 / grid.bpm) & (beats < active[-1] + 60 / grid.bpm)
        return beats[keep]

    options = [trim(grid.beats)]
    if grid.offbeat == 0.5:  # straight eighths do not tell beat from offbeat, harmony does
        options.append(trim((grid.beats[:-1] + grid.beats[1:]) / 2))
    best = None
    for beats in options:
        g = Grid(beats, grid.bpm, grid.offbeat, grid.agreement, grid.drift)
        notes = transcribe(pitched, g.slots())
        f, b, _ = beat_features(notes)
        x = np.vstack([_unit(f), _unit(b)])
        change = float((1 - (x[:, 1:] * x[:, :-1]).sum(axis=0) / 2).mean())
        if best is None or change > best[0]:
            best = change, g, notes
    _, grid, notes = best
    attacks = find_attacks(y, grid.slots())
    edges = np.clip((grid.beats * SR / HOP).astype(int), 0, len(rms))
    loud = np.array([np.sqrt((rms[a:b] ** 2).mean()) if b > a else 0 for a, b in zip(edges, edges[1:])])
    db = 20 * np.log10(np.maximum(loud, 1e-6) / loud.max())
    silent = db < -40
    full, bass, _ = beat_features(notes)
    low = bass_attacks(y, grid.beats)
    bars = place_bars(notes, attacks, silent, low)
    return Song(len(y) / SR, grid, notes, attacks, np.maximum(db, -60), bars, find_chords(full, bass, silent, bars), low)


def bar_table(song: Song) -> list[dict]:
    rows = []
    for i, (a, b) in enumerate(zip(song.bars, song.bars[1:]), 1):
        cs = song.chords[a:b]
        shown = [c if j == 0 or c != cs[j - 1] else "." for j, c in enumerate(cs)]
        rows.append({"bar": i, "time": clock(song.time(a)), "beats": b - a, "chords": " ".join(shown),
                     "db": round(float(song.loudness[a:b].mean()), 1),
                     "attacks": int(song.attacks[a * SLOTS: b * SLOTS].sum())})
    return rows


def find_boundaries(song: Song, limit: int = 14) -> list[dict]:
    """Bar lines where something audible changes, with the reasons. Candidates, not a verdict."""
    full, bass, _ = beat_features(song.notes)
    out = []
    for b in song.bars[1:-1]:
        before, after = slice(max(0, b - 8), b), slice(b, min(song.n_beats, b + 8))
        if after.stop - after.start < 4:
            continue
        reasons, weight = [], 0.0
        jump = float(np.median(song.loudness[after]) - np.median(song.loudness[before]))
        if abs(jump) > 2.5:
            reasons.append(f"loudness {jump:+.0f} dB")
            weight += min(abs(jump), 10) / 5
        busy = [song.attacks[x.start * SLOTS: x.stop * SLOTS].mean() * SLOTS for x in (before, after)]
        if abs(busy[1] - busy[0]) > 0.35:
            reasons.append(f"attacks per beat {busy[0]:.1f} -> {busy[1]:.1f}")
            weight += abs(busy[1] - busy[0])
        if "-" in song.chords[max(0, b - 4): b + 1]:
            reasons.append("silence just before")
            weight += 1.5
        wide = [full[:, max(0, b - 24): b], full[:, b: b + 24]]
        (k0, m0), (k1, m1) = find_key(wide[0]), find_key(wide[1])
        if k0 != k1 and min(m0, m1) > 0.03:
            reasons.append(f"key {k0} -> {k1}")
            weight += 1.0
        x = [np.concatenate([_unit(f[:, w].mean(axis=1)) for f in (full, bass)]) for w in (before, after)]
        novelty = 1 - float(x[0] @ x[1]) / 2
        if novelty > 0.2:
            reasons.append(f"new harmony ({novelty:.2f})")
            weight += 2 * novelty
        if reasons:
            out.append({"bar": song.bar_of(b), "time": clock(song.time(b)), "beat": b,
                        "weight": round(weight, 2), "reasons": reasons})
    out.sort(key=lambda r: r["weight"], reverse=True)
    kept: list[dict] = []
    for c in out:
        if all(abs(c["beat"] - k["beat"]) >= 6 for k in kept):
            kept.append(c)
    return sorted(kept[:limit], key=lambda r: r["beat"])


# --- checking an interpretation ---------------------------------------------


def parse_clock(text: str) -> float:
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + float(seconds)


def to_beat(song: Song, text: str) -> int:
    exact = float(np.interp(parse_clock(text), song.grid.beats, np.arange(len(song.grid.beats))))
    if abs(exact - round(exact)) > 0.3:
        raise ValueError(f"{text} is between two beats, nearest is {clock(song.time(round(exact)))}")
    return int(np.clip(round(exact), 0, song.n_beats))


def chance_level(m: Matcher, a: tuple[int, int], length: int) -> float:
    """What a passage scores against unrelated spots in the same song (95th percentile)."""
    scores = [max(m.score(a[0], length, b, s) for s in range(12))
              for b in range(m.n - length) if abs(b - a[0]) >= 8]
    return float(np.percentile(scores, 95))


def compare(song: Song, m: Matcher, a: tuple[int, int], b: tuple[int, int]) -> dict:
    """How does passage b relate to passage a: same material, transposed, stretched, busier?"""
    da, db = describe(song, *a), describe(song, *b)
    length = min(a[1] - a[0], b[1] - b[0])
    speeds = {name: m.best(a, b, k) for name, k in (("same speed", 1.0), ("half speed", 2.0), ("double speed", 0.5))}
    speed = max(speeds, key=lambda k: speeds[k][0])
    return {
        "best_fit": speed,
        "similarity": round(speeds[speed][0], 2),
        "chance_level": round(chance_level(m, a, length), 2),
        "semitones": speeds[speed][1],
        "attacks_ratio": round(db["attacks_per_beat"] / max(da["attacks_per_beat"], 0.01), 2),
        "chord_length_ratio": round(db["beats_per_chord"] / max(da["beats_per_chord"], 0.01), 2),
        "loudness_change_db": round(db["loudness_db"] - da["loudness_db"], 1),
    }


def find_motif(song: Song, motif: dict) -> dict:
    """Find a short tune by its melody alone, on eighths, in any key. The harmony may differ."""
    n = song.notes.shape[1] * 2 // SLOTS
    eighths = song.notes[:, : n * 2].reshape(len(PITCHES), n, 2).max(axis=2)
    mel = np.zeros((12, n))
    for i, p in enumerate(PITCHES):
        if 60 <= p <= 72:
            mel[p % 12] += eighths[i]
    mel = _unit(mel)
    mel = _unit(mel - mel.mean(axis=0))
    a, length = to_beat(song, motif["start"]) * 2, int(motif["beats"] * 2)
    sim = np.array([[(np.roll(mel[:, a: a + length], s, axis=0) * mel[:, b: b + length]).sum() / length
                     for b in range(n - length)] for s in range(12)])

    def hit(b: int, s: int) -> dict:
        return {"time": clock(song.time(b / 2)), "beat": b / 2, "semitones": s, "similarity": round(float(sim[s, b]), 2)}

    found: list[dict] = []
    for b in np.argsort(-sim.max(axis=0)):
        if sim[:, b].max() < 0.8:
            break
        if all(abs(b / 2 - f["beat"]) * 2 >= length for f in found):
            found.append(hit(int(b), int(sim[:, b].argmax())))
    claimed = []
    for c in motif.get("claimed", []):
        b = to_beat(song, c["at"]) * 2
        claimed.append({**hit(b, c["semitones"]),
                        "better_than": round(float((sim[c["semitones"]] < sim[c["semitones"], b]).mean()), 3)})
    return {"found_at": sorted(found, key=lambda f: f["beat"]), "claimed": claimed}


def check_passages(song: Song, m: Matcher, claims: list[dict]) -> list[dict]:
    """Claims that part of one section returns somewhere else, e.g. only the last line."""
    out = []
    for c in claims:
        a, b, n, s = to_beat(song, c["from"]), to_beat(song, c["at"]), c["beats"], c.get("semitones", 0)
        others = [max(m.score(a, n, o, k) for k in range(12)) for o in range(m.n - n) if min(abs(o - a), abs(o - b)) >= 4]
        value, chance = m.score(a, n, b, s), float(np.percentile(others, 95))
        out.append({**c, "similarity": round(value, 2), "chance_level": round(chance, 2), "holds": value > chance})
    return out


def check_sections(song: Song, m: Matcher, plan: dict, auto_bars: list[int]) -> tuple[list[dict], list[dict]]:
    starts = [to_beat(song, s["start"]) for s in plan["sections"]] + [song.n_beats]
    spans = {s["name"]: (a, b) for s, a, b in zip(plan["sections"], starts, starts[1:])}
    sections = []
    for s in plan["sections"]:
        a, b = spans[s["name"]]
        row = {**s, "start_beat": a, "end_beat": b, "bar_line_found_unaided": a in auto_bars,
               "first_bar": song.bar_of(a), **describe(song, a, b)}
        if "same_as" in s:
            c = compare(song, m, spans[s["same_as"]], (a, b))
            row["check"] = {**c, "holds": c["similarity"] > c["chance_level"]
                            and c["semitones"] == s.get("semitones", 0) and c["best_fit"] == s.get("speed", "same speed")}
        sections.append(row)
    motifs = [{**mo, **find_motif(song, mo)} for mo in plan.get("motifs", [])]
    return sections, motifs


def average_chords(song: Song, sections: list[dict]) -> list[dict]:
    """Chords of a returning section, averaged over its returns. Cleaner than any single pass."""
    full, bass, _ = beat_features(song.notes)
    silent = np.array([c == "-" for c in song.chords])
    out = []
    for first in sections:
        twins = [s for s in sections if s.get("same_as") == first["name"] and s["check"]["holds"]
                 and s["check"]["best_fit"] == "same speed"]
        if not twins:
            continue
        group, a = [first, *twins], first["start_beat"]
        n = min(s["beats"] for s in group)
        shifts = [s.get("semitones", 0) if s is not first else 0 for s in group]
        f, b = (sum(np.roll(_unit(x[:, s["start_beat"]: s["start_beat"] + n]), -k, axis=0) for s, k in zip(group, shifts))
                for x in (full, bass))
        bars = [x - a for x in song.bars if a <= x < a + n] + [n]
        chords = find_chords(f, b, silent[a: a + n], bars)
        lines = [" ".join(c if j == 0 or c != chords[x + j - 1] else "." for j, c in enumerate(chords[x:y]))
                 for x, y in zip(bars, bars[1:])]
        out.append({"sections": [s["name"] for s in group], "key": first.get("center", first["key"]), "bars": lines})
    return out


def write_html(path: Path, audio: Path, song: Song, evidence: dict, title: str) -> None:
    data = {
        "title": title, "audio": audio.resolve().as_uri(), "beats": [round(float(b), 3) for b in song.grid.beats],
        "loudness": [round(float(x), 1) for x in song.loudness], "chords": song.chords, "bars": song.bars,
        "attacks": song.attacks.reshape(-1, SLOTS).sum(axis=1).tolist(),
        "sections": evidence["sections"], "motifs": evidence["motifs"], "table": evidence["bars"],
    }
    template = Path(__file__).with_name("map_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data).replace("</", "<\\/")
    path.write_text(template.replace("__DATA__", payload), encoding="utf-8")


def report(song: Song, evidence: dict) -> str:
    g = song.grid
    feel = "straight" if g.offbeat == 0.5 else "swing"
    out = [f"tempo {g.bpm:.2f} BPM, {feel} (offbeat at {g.offbeat:.2f} of the beat), {g.agreement:.0%} of windows agree, "
           f"drift {g.drift:.2f} beats, first beat {clock(song.time(0))}"]
    if g.agreement < 0.7:
        out.append("WARNING: the beat is not clear, bar lines below are not reliable")
    out.append("\nbars")
    for r in evidence["bars"]:
        out.append(f"{r['bar']:4d} {r['time']:>7} {r['beats']}/4 {r['db']:6.1f}dB {r['attacks']:3d} attacks  {r['chords']}")
    out.append("\nboundary candidates")
    for r in evidence["boundaries"]:
        out.append(f"  bar {r['bar']:3d} {r['time']:>7} [{r['weight']:.1f}] {', '.join(r['reasons'])}")
    out.append("\nrepeats")
    for r in evidence["repeats"]:
        out.append(f"  bar {r['from_bar']:3d} ({r['from_time']}) -> bar {r['to_bar']:3d} ({r['to_time']}) "
                   f"{r['beats']:3d} beats, +{r['semitones']} semitones, {r['similarity']} ({r['sigmas']} sigma)")
    if "sections" in evidence:
        out.append("\nsections")
    for s in evidence.get("sections", []):
        unsure = "?" if s["key_margin"] < 0.05 else ""
        out.append(f"  {s['name']:<10} bar {s['first_bar']:3d}  {s['time']:<14} {s['beats']:3d} beats  {s['key'] + unsure:<10} "
                   f"{s['loudness_db']:6.1f}dB  {s['attacks_per_beat']:.2f} attacks/beat  {s['beats_per_chord']:.1f} beats/chord"
                   + ("" if s["bar_line_found_unaided"] else "  (bar line set by hand)"))
        if c := s.get("check"):
            out.append(f"    {'OK  ' if c['holds'] else 'FAIL'} same as {s['same_as']}: {c['best_fit']}, +{c['semitones']} "
                       f"semitones, {c['similarity']} (chance {c['chance_level']}), attacks x{c['attacks_ratio']}, "
                       f"chord length x{c['chord_length_ratio']}, {c['loudness_change_db']:+} dB")
    for c in evidence.get("averaged", []):
        out.append(f"\nchords averaged over {', '.join(c['sections'])} ({c['key']})")
        out += ["  " + " | ".join(c["bars"][i: i + 4]) for i in range(0, len(c["bars"]), 4)]
    if evidence.get("passages"):
        out.append("\npassages")
    for c in evidence.get("passages", []):
        out.append(f"  {'OK  ' if c['holds'] else 'FAIL'} {c['name']}: {c['from']} -> {c['at']}, {c['beats']} beats, "
                   f"+{c.get('semitones', 0)} semitones, {c['similarity']} (chance {c['chance_level']})")
    for mo in evidence.get("motifs", []):
        out.append(f"\nmotif {mo['name']}")
        out += [f"  found   {h['time']:>7} +{h['semitones']} semitones, {h['similarity']}" for h in mo["found_at"]]
        out += [f"  claimed {h['time']:>7} +{h['semitones']} semitones, {h['similarity']}, "
                f"better than {h['better_than']:.0%} of all spots" for h in mo["claimed"]]
    return "\n".join(out)


def build_map(audio: Path, plan: dict | None = None) -> tuple[Song, dict]:
    y, _ = librosa.load(audio, sr=SR, mono=True)
    song = analyze(y)
    auto_bars = song.bars
    if plan:
        anchors = [s["start"] for s in plan["sections"][1:]] + plan.get("bar_lines", [])
        silent = np.array([c == "-" for c in song.chords])
        song.bars = place_bars(song.notes, song.attacks, silent, song.low, tuple(to_beat(song, a) for a in anchors))
        full, bass, _ = beat_features(song.notes)
        song.chords = find_chords(full, bass, silent, song.bars)
    matcher = Matcher(song.notes)
    evidence = {"tempo_bpm": round(song.grid.bpm, 2), "offbeat": round(song.grid.offbeat, 2),
                "beat_agreement": round(song.grid.agreement, 2), "drift_beats": round(song.grid.drift, 2),
                "bars": bar_table(song), "boundaries": find_boundaries(song), "repeats": find_repeats(matcher, song)}
    if plan:
        evidence["sections"], evidence["motifs"] = check_sections(song, matcher, plan, auto_bars)
        evidence["passages"] = check_passages(song, matcher, plan.get("passages", []))
        evidence["chart"] = check_chart(song, evidence["sections"])
        evidence["chart_shift"] = [chart_shift(song, s, evidence["sections"]) for s in evidence["sections"] if "chart" in s]
        evidence["averaged"] = average_chords(song, evidence["sections"])
    return song, evidence


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--sections", type=Path, help="interpretation to check (JSON, see analysis/README.md)")
    ap.add_argument("--out", type=Path, help="folder for map.json, map.txt and map.html (default build/song_map/<audio name>)")
    args = ap.parse_args()

    plan = json.loads(args.sections.read_text(encoding="utf-8")) if args.sections else None
    song, evidence = build_map(args.audio, plan)
    out = args.out or Path("build/song_map") / args.audio.stem
    out.mkdir(parents=True, exist_ok=True)
    if plan:
        write_html(out / "map.html", args.audio, song, evidence, plan["title"])
    text = report(song, evidence)
    print(text)
    (out / "map.txt").write_text(text, encoding="utf-8")
    (out / "map.json").write_text(json.dumps(evidence, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

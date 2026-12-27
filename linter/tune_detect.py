"""Suggest, bar by bar, which part carries the tune - from the notes alone, as a proposal to confirm.

Used by flex5_lint.py when no tune is given (--reference / --tune-part). The suggestion is never
used by the rules unless the user accepts it, because it is right in roughly 80-95% of bars.

How it decides (tested 2026-12-26 against the known tunes of Scharnagl's sextet "The Story" and a 6/8 pop ballad for quintet:
94% / 81% of bars right, per-bar clues alone 85% / 55%):
1. Per bar and part, how tune-like the part is: busy, varied pitches, stepwise, few repeated
   notes, on top, own rhythm (not the block rhythm of the others), sounding most of the bar.
2. Recurrence: a run of RUN intervals that also occurs at least MIN_GAP beats away in another
   part. A tune comes back and moves between parts; accompaniment figures stay in their part.
   Intervals only, so key changes and octaves do not matter.
3. One best path through the piece that prefers staying in a part (SWITCH_PENALTY per change).
The bass part is never a candidate.
Known misses: a line in the tune's rhythm a third above it, a low tune under a stepwise top line,
bars of one held note.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict

WEIGHTS = {"act": 1.0, "var": 1.0, "step": 1.0, "rep": -1.0, "top": 1.0, "own": 1.0, "sound": 0.5, "xrep": 3.0}
SWITCH_PENALTY = 1.0
SILENT_SCORE = -2.0
RUN = 5
MIN_GAP = 8.0  # beats


def _melodic_notes(events) -> list[tuple[float, float, int]]:
    """(start, end, midi) of one note per onset (the first, if a part has chords)."""
    seen, out = set(), []
    for ev in events:
        if ev[0] not in seen:
            seen.add(ev[0])
            out.append((ev[0], ev[1], ev[3].midi))
    return out


def _cross_recurring(notes: dict[str, list]) -> dict[str, list[bool]]:
    """Per part and note: is it inside an interval run that recurs MIN_GAP away in another part?"""
    grams = defaultdict(list)
    for p, seq in notes.items():
        for i in range(len(seq) - RUN):
            ivs = tuple(seq[j + 1][2] - seq[j][2] for j in range(i, i + RUN))
            if sum(1 for v in ivs if v == 0) >= 3 or len({abs(v) for v in ivs}) < 3:
                continue  # repeated notes and two-note figures carry no identity
            grams[ivs].append((p, i, seq[i][0]))
    hit = {p: [False] * len(seq) for p, seq in notes.items()}
    for occs in grams.values():
        for p, i, t in occs:
            if any(q != p and abs(tq - t) >= MIN_GAP for q, _j, tq in occs):
                for k in range(i, i + RUN + 1):
                    hit[p][k] = True
    return hit


def bar_features(measures, voice_events, slices, candidates) -> dict[int, dict[str, dict[str, float]]]:
    notes = {p: _melodic_notes(voice_events.get(p, [])) for p in candidates}
    xrep = _cross_recurring(notes)
    starts = [s for s, _e, _n in measures]
    by_bar = {p: defaultdict(list) for p in candidates}  # bar index -> note indices
    for p, seq in notes.items():
        for k, (on, _off, _m) in enumerate(seq):
            bi = bisect_right(starts, on + 1e-6) - 1
            if 0 <= bi < len(measures):
                by_bar[p][bi].append(k)
    top_time = defaultdict(float)  # (bar index, part) -> time as highest sounding part
    for s_start, s_end, meta in slices:
        if not meta:
            continue
        high = max(meta, key=lambda v: meta[v][2].midi)
        bi = bisect_right(starts, s_start + 1e-6) - 1
        while 0 <= bi < len(measures) and measures[bi][0] < s_end:
            ov = min(s_end, measures[bi][1]) - max(s_start, measures[bi][0])
            if ov > 0:
                top_time[(bi, high)] += ov
            bi += 1
    feats = {}
    for bi, (b_s, b_e, num) in enumerate(measures):
        bar_len = b_e - b_s
        onsets = {p: {round(notes[p][k][0], 3) for k in by_bar[p][bi]} for p in candidates}
        row = {}
        for p in candidates:
            idx = by_bar[p][bi]
            if not idx:
                continue
            seq = [notes[p][k][2] for k in ([idx[0] - 1] if idx[0] > 0 else []) + idx]
            ivs = [abs(b - a) for a, b in zip(seq, seq[1:])]
            others_on = Counter(o for q in candidates if q != p for o in onsets[q])
            row[p] = {
                "act": float(len(idx)),
                "var": len({notes[p][k][2] % 12 for k in idx}) / len(idx),
                "step": sum(1 for i in ivs if 1 <= i <= 4) / len(ivs) if ivs else 0.0,
                "rep": sum(1 for i in ivs if i == 0) / len(ivs) if ivs else 0.0,
                "top": top_time[(bi, p)] / bar_len,
                "own": sum(1 for o in onsets[p] if others_on[o] < 2) / len(onsets[p]),
                "sound": min(1.0, sum(min(notes[p][k][1], b_e) - notes[p][k][0] for k in idx) / bar_len),
                "xrep": sum(xrep[p][k] for k in idx) / len(idx),
            }
        if row:
            most = max(f["act"] for f in row.values())
            for f in row.values():
                f["act"] /= most
        feats[num] = row
    return feats


def suggest_tune(measures, voice_events, slices, order, bass_voice: str | None) -> list[tuple[str, int, int]]:
    """Stretches (part, first bar, last bar) where the tune probably is; bars nobody but the bass
    plays in are left out."""
    candidates = [p for p in order if p != bass_voice]
    if not candidates or not measures:
        return []
    feats = bar_features(measures, voice_events, slices, candidates)
    bars = [num for _s, _e, num in measures]
    best = {p: (0.0, []) for p in candidates}
    for num in bars:
        row = feats.get(num, {})
        local = {p: sum(WEIGHTS[k] * row[p][k] for k in WEIGHTS) if p in row else SILENT_SCORE for p in candidates}
        new = {}
        for p in candidates:
            score, path = max(((best[q][0] - (SWITCH_PENALTY if q != p else 0.0), best[q][1]) for q in candidates),
                              key=lambda x: x[0])
            new[p] = (score + local[p], path + [p])
        best = new
    path = max(best.values(), key=lambda x: x[0])[1]
    stretches: list[list] = []
    for i, (num, part) in enumerate(zip(bars, path)):
        if part not in feats.get(num, {}):
            continue  # the chosen part is silent here: no tune claimed for this bar
        if stretches and stretches[-1][0] == part and i > 0 and stretches[-1][2] == bars[i - 1]:
            stretches[-1][2] = num
        else:
            stretches.append([part, num, num])
    return [tuple(s) for s in stretches]


def stretches_to_spec(stretches) -> str:
    """The --tune-part text for a list of stretches, so a suggestion can be edited and passed back."""
    return ", ".join(f"{p}:{a}-{b}" if a != b else f"{p}:{a}" for p, a, b in stretches)

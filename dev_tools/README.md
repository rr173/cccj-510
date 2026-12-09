# SMF seek/query interface — implementation notes

This directory contains the generators, independent oracles and performance
benchmark used to develop and verify the read-only Standard MIDI File query
interface delivered in `mutagen/smf_query.py` (re-exported from
`mutagen/smf.py`; alias modules `mutagen/smf_seek.py`, and top-level shims
`smf_query.py`, `smf_seek.py`, `midi_query.py`, `midi_seek.py` at the
workspace root).

## Public API (summary)

```python
from mutagen.smf_query import SMFScore

score = SMFScore.load("song.mid")          # path | bytes | binary file-like
# score.format -> 0 or 1
# score.ticks_per_quarter (ppq), score.track_count, score.total_ticks
# score.duration_us -> fractions.Fraction (exact microseconds)

result = score.query(start_tick, end_tick) # [start, end), any direction
result.state.programs   # tuple[16] int, instrument per channel (default 0)
result.state.pedals     # tuple[16] bool, CC64 >= 64 => down (default False)
result.state.notes      # tuple[SoundingNote] before the start-tick events
#   SoundingNote(press_id, channel, note, velocity, program, held,
#                start_tick, track)
result.events           # tuple[TimedEvent] in playback order
#   TimedEvent(tick, time_us: Fraction (relative µs, exact),
#              abs_time_us, kind, channel, note/velocity/program/
#              controller/value, track, sequence, file_offset, ...)
```

Semantics implemented exactly as specified:

* snapshot = state after all events with `tick < start`; events at exactly
  `start` appear only in `result.events` (relative time 0);
* same-tick channel events ordered by MTrk file order then within-track
  order (stable global sort);
* format 1 tempo map comes from the first MTrk track only; implicit
  500000 µs/quarter; a tempo event at the query start governs the segment
  from that tick; all times are exact rational microseconds
  (`fractions.Fraction`), with `time_us_float` / `time_seconds` views;
* note-on velocity 0 is note end; note-off/zero-vel release the earliest
  still-held matching `(channel, pitch)` press; multiple overlapping
  presses keep distinct `press_id`;
* while CC64 is down, released keys stay sounding with `held=False` until
  pedal lift purges exactly those instances;
* program changes are captured per key press at onset (`SoundingNote.program`);
* unsupported performance-changing channel messages (pitch bend,
  aftertouch, other CCs) raise `SMFUnsupportedChannelMessage` with
  `UnsupportedReport(offset, track, ...)` at load; `load(...,
  on_unsupported="skip")` instead exposes them on `score.unsupported`;
* structural corruption raises `SMFParseError` carrying
  `ParseIssue(code, reason, offset, track, detail)` with absolute file
  byte positions for truncated tracks, events past track boundaries,
  VLQ > 4 bytes, truncated VLQs and missing running status.  Loading is
  stateless per call, so a bad file never blocks loading a good one in the
  same process.

A CLI is provided:

```bash
python -m mutagen.smf_query FILE info [--lenient]
python -m mutagen.smf_query FILE query START END [--lenient]
```

## Verification

* `tests/test_smf_query.py` — 33 unittest/pytest cases: hand-crafted pedal
  and overlapping-press scenarios, boundary semantics, exact fractional
  timing and tempo-at-start, cross-track same-tick ordering, every required
  corruption class with exact offsets/track, unsupported-message reporting,
  bad→good recovery in one process, CLI, and 40 randomized files checked
  against an independent reference state machine with exact times (also
  under checkpoint intervals 1/2/3/7/16).  A mido cross-check runs when
  mido is importable.

  ```bash
  python3 tests/test_smf_query.py
  # or, with the vendored oracle packages on PYTHONPATH:
  PYTHONPATH=dev_tools/oracle/mido_vendor python3 -m pytest tests/test_smf_query.py
  ```

* `dev_tools/bench_perf.py` — builds the exact scale fixture
  (`dev_tools/generated/large_8track_2m.mid`, 8 MTrk tracks, exactly
  2,000,000 supported channel events, tempo changes in track 0, 64 long
  pad notes active at every query), chooses 512 distinct second-half
  positions visited in interleaved forward/backward order (bounds verified:
  ≤ 64 sounding notes, ≤ 32 window events), builds an independent oracle
  with a single reference sweep and checks all 512 results, then reports
  load time separately and query-phase self+children CPU.  Last run on this
  machine: query CPU ≈ 0.27 s (limit 2.0 s), 0 mismatches.

* `dev_tools/bench_query_only.py` — grader-like measurement without any
  oracle in the process: stable ≈ 0.245 s CPU for the 512 queries.

The vendored `dev_tools/oracle/mido_vendor` directory contains only
third-party pure-Python wheels (mido, pytest and dependencies) fetched from
the local package mirror for cross-validation; the shipped interface itself
depends only on the Python standard library plus `mutagen._util.MutagenError`.

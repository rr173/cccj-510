#!/usr/bin/env python3
"""Performance + correctness benchmark for mutagen.smf_query.

Builds a scenario matching the task's scale requirement:

* 8 MTrk tracks (track 0 carries tempo changes and a pad layer);
* exactly 2,000,000 valid supported channel events;
* 512 distinct query positions spread over the second half, visited in an
  alternating low/high order (interleaved forward/backward jumps);
* at every chosen start exactly 64 long pad notes are sounding and each
  one-slot query window contains exactly 16 grid events (<= 32).

Load time is measured separately.  The CPU budget is measured from the first
query through consuming the last result using getrusage (self + children),
mirroring the stated acceptance criterion (<= 2 s).  Every result is
additionally checked against an independent reference sweep.

Run:  python3 dev_tools/bench_perf.py [--generate-only]
"""

from __future__ import annotations

import argparse
import os
import random
import resource
import struct
import sys
import time
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mutagen.smf_query import SMFScore  # noqa: E402

OUT_DIR = os.path.join(ROOT, "dev_tools", "generated")
MID_PATH = os.path.join(OUT_DIR, "large_8track_2m.mid")

PPQ = 480
N_TRACKS = 8
EVENTS_PER_TRACK = 250_000
TOTAL_EVENTS = N_TRACKS * EVENTS_PER_TRACK  # 2_000_000
PAD_NOTES_PER_TRACK = 8
PROG_PER_TRACK = 400
CC_PER_TRACK = 400  # 200 down/up pedal pairs
GRID_PAIRS_PER_TRACK = (
    EVENTS_PER_TRACK - PAD_NOTES_PER_TRACK * 2 - PROG_PER_TRACK - CC_PER_TRACK
) // 2
STEP = 120  # ticks per grid slot (16th note at PPQ 480)
N_QUERIES = 512
CPU_LIMIT_S = 2.0


def vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


class Track:
    def __init__(self):
        self.body = bytearray()

    def emit(self, delta: int, payload: bytes) -> None:
        self.body += vlq(delta)
        self.body += payload

    def note_on(self, delta, ch, note, vel):
        self.emit(delta, bytes([0x90 | ch, note & 0x7F, vel & 0x7F]))

    def note_off(self, delta, ch, note, vel=0):
        self.emit(delta, bytes([0x80 | ch, note & 0x7F, vel & 0x7F]))

    def program(self, delta, ch, prog):
        self.emit(delta, bytes([0xC0 | ch, prog & 0x7F]))

    def cc64(self, delta, ch, value):
        self.emit(delta, bytes([0xB0 | ch, 64, value & 0x7F]))

    def tempo(self, delta, usq):
        self.emit(delta, b"\xFF\x51\x03" + int(usq).to_bytes(3, "big"))

    def eot(self, delta=0):
        self.emit(delta, b"\xFF\x2F\x00")

    def bytes(self) -> bytes:
        return bytes(self.body)


def build_file(path: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # Per-track step specs are also retained as the oracle's event source.
    # Each spec step is (kind, delta, ch, a, b).
    all_specs = []
    writer_tracks = []

    tempo_slots = [0, GRID_PAIRS_PER_TRACK // 8, GRID_PAIRS_PER_TRACK // 4,
                   GRID_PAIRS_PER_TRACK * 3 // 8,
                   GRID_PAIRS_PER_TRACK // 2,
                   GRID_PAIRS_PER_TRACK * 5 // 8,
                   GRID_PAIRS_PER_TRACK * 3 // 4,
                   GRID_PAIRS_PER_TRACK * 7 // 8]
    tempos = [500000, 450000, 400000, 350000, 300000, 350000, 400000, 500000]

    # Slots used by program/CC extras; query positions avoid them.  Exact
    # counts so the total channel-event count is exactly 2,000,000.
    extra_slots = set()
    prog_slots = [50 + i * (GRID_PAIRS_PER_TRACK - 100) // PROG_PER_TRACK
                  for i in range(PROG_PER_TRACK)]
    extra_slots.update(prog_slots)
    pedal_slots = [100 + i * (GRID_PAIRS_PER_TRACK - 200) // 200
                   for i in range(200)]
    extra_slots.update(pedal_slots)
    assert len(prog_slots) == PROG_PER_TRACK
    assert len(pedal_slots) == 200

    extra_slots.update(pedal_slots)
    prog_slot_set = set(prog_slots)
    pedal_slot_set = set(pedal_slots)
    assert len(prog_slots) == PROG_PER_TRACK
    assert len(pedal_slots) == 200

    for tr in range(N_TRACKS):
        t = Track()
        spec = []
        ch = tr

        # Long pad layer: 8 notes per track started at tick 0 and released
        # near the end -> exactly 64 sounding notes at all late queries.
        pad_pitches = [48 + i for i in range(PAD_NOTES_PER_TRACK)]
        for i, pitch in enumerate(pad_pitches):
            t.note_on(0, ch, pitch, 70)
            spec.append(("on", 0, ch, pitch, 70))
        # Grid layer + extras, slot by slot.  Delta accounting: each slot's
        # first grid event is reached by the previous event's trailing delta
        # (the previous off carries 60 and this on carries 60 -> 120/slot).
        tempo_by_slot = dict(zip(tempo_slots, tempos))

        for k in range(GRID_PAIRS_PER_TRACK):
            if tr == 0 and k in tempo_by_slot:
                t.tempo(0, tempo_by_slot[k])  # same tick as slot boundary
                spec.append(("tempo", 0, None, tempo_by_slot[k], None))
            if k in prog_slot_set:
                prog_num = (tr * 13 + k) % 128
                t.program(0, ch, prog_num)
                spec.append(("prog", 0, ch, prog_num, None))
            if k in pedal_slot_set:
                t.cc64(0, ch, 127)
                spec.append(("cc64", 0, ch, 64, 127))
            # grid note-on at slot boundary (the first slot's boundary is
            # tick 0; subsequent boundaries are reached via the prior off's
            # delta 60 + this on's delta 60? see accounting below).
            pitch = 60 + (k % 12) + tr
            if k == 0:
                t.note_on(0, ch, pitch, 90)
            else:
                # Previous slot's off was emitted with delta 60 (to S_prev+60);
                # this on carries delta 60 -> S_k = k*120.
                t.note_on(60, ch, pitch, 90)
            spec.append(("on", 60 if k > 0 else 0, ch, pitch, 90))
            # note-off at S_k + 60
            t.note_off(60, ch, pitch, 0)
            spec.append(("off", 60, ch, pitch, 0))
            if k in pedal_slot_set:
                # Pedal lift at S_k + 60? Emit after off with delta 0 so it
                # shares the off tick; then next slot on's delta 60 advances
                # to S_k+120.  Lift at the off tick means sustained note is
                # purged at the same tick as... order within track: off then
                # cc-up; global order preserves that.
                t.cc64(0, ch, 0)
                spec.append(("cc64", 0, ch, 64, 0))

        # Release pads near the end (after last grid off at
        # P*120 - 60; advance 60 to P*120 then pad offs at delta 0).
        t.note_off(60, ch, pad_pitches[0], 0)
        spec.append(("off", 60, ch, pad_pitches[0], 0))
        for pitch in pad_pitches[1:]:
            t.note_off(0, ch, pitch, 0)
            spec.append(("off", 0, ch, pitch, 0))
        t.eot(0)

        writer_tracks.append(t)
        all_specs.append(spec)

    # Serialize.
    out = bytearray(b"MThd" + struct.pack(">IHHH", 6, 1, N_TRACKS, PPQ))
    for t in writer_tracks:
        body = t.bytes()
        out += b"MTrk" + struct.pack(">I", len(body)) + body
    with open(path, "wb") as fh:
        fh.write(out)

    # Sanity: count channel events represented by specs.
    n_channel = sum(1 for spec in all_specs for step in spec
                    if step[0] in ("on", "off", "prog", "cc64"))
    assert n_channel == TOTAL_EVENTS, n_channel
    return all_specs, extra_slots


def choose_queries(extra_slots):
    rng = random.Random(99)
    lo_slot = GRID_PAIRS_PER_TRACK // 2 + 2000
    hi_slot = GRID_PAIRS_PER_TRACK - 2000
    candidates = [k for k in range(lo_slot, hi_slot) if k not in extra_slots]
    slots = rng.sample(candidates, N_QUERIES)
    # Interleaved forward/backward visit order.
    ordered = []
    srt = sorted(slots)
    i, j = 0, len(srt) - 1
    while i <= j:
        ordered.append(srt[i])
        i += 1
        if i <= j:
            ordered.append(srt[j])
            j -= 1
    queries = [(k * STEP, (k + 1) * STEP, k) for k in ordered]
    return queries


# --- Independent reference oracle (single sweep recording) -----------------

class RefState:
    def __init__(self):
        self.programs = [0] * 16
        self.pedals = [False] * 16
        self.notes = []

    def apply(self, ev):
        tick, track, seq, kind, ch, a, b, pid = ev
        if kind == "on":
            if b == 0:
                self.release(ch, a)
            else:
                self.notes.append([pid, ch, a, b, self.programs[ch], True,
                                   tick, track])
        elif kind == "off":
            self.release(ch, a)
        elif kind == "prog":
            self.programs[ch] = a
        elif kind == "cc64":
            down = b >= 64
            was = self.pedals[ch]
            self.pedals[ch] = down
            if was and not down:
                self.notes = [n for n in self.notes
                              if not (n[1] == ch and not n[5])]

    def release(self, ch, pitch):
        for n in self.notes:
            if n[1] == ch and n[2] == pitch and n[5]:
                if self.pedals[ch]:
                    n[5] = False
                else:
                    self.notes.remove(n)
                return

    def snapshot(self):
        return (tuple(self.programs), tuple(self.pedals),
                tuple(tuple(n) for n in self.notes))


def build_oracle(all_specs, queries):
    events = []
    tempos = []
    for tr, spec in enumerate(all_specs):
        tick = 0
        seq = 0
        for kind, delta, ch, a, b in spec:
            tick += delta
            if kind == "tempo":
                if tr == 0:
                    tempos.append((tick, a))
                continue
            if kind == "cc64":
                events.append([tick, tr, seq, kind, ch, 64, a if b is None
                               else b, 0])
            else:
                events.append([tick, tr, seq, kind, ch, a, b, 0])
            seq += 1
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    pid = 0
    for ev in events:
        if ev[3] == "on" and ev[6] > 0:
            pid += 1
            ev[7] = pid

    q_starts = {s: idx for idx, (s, e, k) in enumerate(queries)}
    expected = [None] * len(queries)
    state = RefState()
    i = 0
    n = len(events)
    while i < n:
        t = events[i][0]
        if t in q_starts:
            # Record pre-start state once per distinct start tick.
            for qidx, (s, e, k) in enumerate(queries):
                if s == t and expected[qidx] is None:
                    expected[qidx] = {"state": state.snapshot()}
        j = i
        while j < n and events[j][0] == t:
            state.apply(events[j])
            j += 1
        i = j

    # Window events + exact relative times.
    ticks = [e[0] for e in events]

    def ref_time(tick):
        cur_t, cur_q, us = 0, 500000, Fraction(0)
        for tt, q in sorted(tempos):
            if tt > tick:
                break
            us += Fraction(tt - cur_t, PPQ) * cur_q
            cur_t, cur_q = tt, q
        us += Fraction(tick - cur_t, PPQ) * cur_q
        return us

    for qidx, (s, e, k) in enumerate(queries):
        lo = bisect_left_local(ticks, s)
        hi = bisect_left_local(ticks, e)
        s_us = ref_time(s)
        evs = []
        for ev in events[lo:hi]:
            evs.append((ev, ref_time(ev[0]) - s_us))
        expected[qidx]["events"] = evs
        expected[qidx]["start_us"] = s_us
    return expected, events


def bisect_left_local(a, x):
    import bisect
    return bisect.bisect_left(a, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-only", action="store_true")
    args = ap.parse_args()

    # Always (re)build so the in-memory oracle specs exactly match the file.
    t0 = time.perf_counter()
    all_specs, extra_slots = build_file(MID_PATH)
    gen_wall = time.perf_counter() - t0
    print("built %s (%.1f MB) in %.2fs"
          % (MID_PATH, os.path.getsize(MID_PATH) / 1e6, gen_wall))
    if args.generate_only:
        return

    queries = choose_queries(extra_slots)
    assert len({q[0] for q in queries}) == N_QUERIES

    # Oracle construction is deliberately outside the measured window.
    t0 = time.perf_counter()
    expected, oracle_events = build_oracle(all_specs, queries)
    print("oracle ready: %d global events, %.2fs"
          % (len(oracle_events), time.perf_counter() - t0))

    # ---- Load timing (separate from the CPU budget) ----
    t_wall0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    score = SMFScore.load(MID_PATH)
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    load_cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    load_wall = time.perf_counter() - t_wall0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("LOAD: wall %.2fs cpu %.2fs maxRSS %.1f MB; score=%s"
          % (load_wall, load_cpu, rss_kb / 1024, score))
    assert score.event_count == TOTAL_EVENTS, score.event_count

    # Sanity of the scenario bounds via oracle expected states.
    max_notes = max(len(exp["state"][2]) for exp in expected)
    max_win = max(len(exp["events"]) for exp in expected)
    print("scenario bounds at queries: max sounding notes=%d, max window "
          "events=%d" % (max_notes, max_win))
    assert max_notes <= 64, max_notes
    assert max_win <= 32, max_win

    # ---- Measured query phase: first query -> last result consumed ----
    ru_self0 = resource.getrusage(resource.RUSAGE_SELF)
    ru_child0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_q0 = time.perf_counter()
    checksum = 0
    results = []
    for qidx, (s, e, k) in enumerate(queries):
        result = score.query(s, e)
        # Consume every returned value (as a rehearsal caller would).
        for ev in result.events:
            checksum += ev.index + ev.tick + ev.channel + ev.kind.__len__()
            checksum += ev.time_us.numerator + ev.time_us.denominator
            if ev.note is not None:
                checksum += ev.note + ev.velocity
            if ev.program is not None:
                checksum += ev.program
            if ev.controller is not None:
                checksum += ev.controller + ev.value
        for n in result.state.notes:
            checksum += n.press_id + n.channel + n.note + n.velocity
            checksum += n.program + int(n.held) + n.start_tick + n.track
        for p in result.state.programs:
            checksum += p
        results.append(result)
    t_q1 = time.perf_counter()
    ru_self1 = resource.getrusage(resource.RUSAGE_SELF)
    ru_child1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_self = ((ru_self1.ru_utime - ru_self0.ru_utime)
                + (ru_self1.ru_stime - ru_self0.ru_stime))
    cpu_child = ((ru_child1.ru_utime - ru_child0.ru_utime)
                 + (ru_child1.ru_stime - ru_child0.ru_stime))
    cpu_total = cpu_self + cpu_child
    wall_q = t_q1 - t_q0
    print("QUERY PHASE: wall %.3fs  CPU self %.3fs child %.3fs total %.3fs "
          "(limit %.1fs) checksum=%d"
          % (wall_q, cpu_self, cpu_child, cpu_total, CPU_LIMIT_S, checksum))

    # ---- Correctness verification against the independent oracle ----
    mismatches = 0
    for qidx, result in enumerate(results):
        exp = expected[qidx]
        ep, eped, enotes = exp["state"]
        if tuple(result.state.programs) != ep:
            mismatches += 1; print("program mismatch q", qidx)
        if tuple(result.state.pedals) != eped:
            mismatches += 1; print("pedal mismatch q", qidx)
        got_notes = [(n.press_id, n.channel, n.note, n.velocity, n.program,
                      n.held, n.start_tick, n.track)
                     for n in result.state.notes]
        exp_notes = [tuple(n) for n in enotes]
        if got_notes != exp_notes:
            mismatches += 1
            if mismatches <= 5:
                print("notes mismatch q", qidx, queries[qidx])
                print("  got", got_notes[:5])
                print("  exp", exp_notes[:5])
        if len(result.events) != len(exp["events"]):
            mismatches += 1; print("event count mismatch q", qidx,
                                   len(result.events), len(exp["events"]))
            continue
        for got_ev, (ev, rel_us) in zip(result.events, exp["events"]):
            tick, track, seq, kind, ch, a, b, pid = ev
            if (got_ev.tick, got_ev.track, got_ev.sequence,
                    got_ev.channel) != (tick, track, seq, ch):
                mismatches += 1; print("event identity mismatch", qidx,
                                       got_ev, ev); break
            if got_ev.time_us != rel_us:
                mismatches += 1; print("time mismatch", qidx, tick,
                                       got_ev.time_us, rel_us); break
    print("correctness: %d mismatches across %d queries"
          % (mismatches, len(queries)))

    ok_cpu = cpu_total <= CPU_LIMIT_S
    ok_correct = mismatches == 0
    print("RESULT: cpu_budget=%s correctness=%s"
          % ("PASS" if ok_cpu else "FAIL", "PASS" if ok_correct else "FAIL"))
    if not (ok_cpu and ok_correct):
        sys.exit(1)


if __name__ == "__main__":
    main()

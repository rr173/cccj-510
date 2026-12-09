#!/usr/bin/env python3
"""Acceptance tests for the read-only SMF query interface.

These tests are self contained (stdlib only) and include:

* hand-built scenarios for the snapshot boundary, pedal semantics,
  overlapping key presses, zero-velocity note ends, program capture and
  same-tick ordering;
* an independent reference state machine and exact rational timing used for
  randomized differential testing against the binary parser;
* strict diagnostics for every required corruption class with byte offsets;
* unsupported-message reporting;
* process-local recovery after a bad file;
* a cross-check against ``mido`` when it is importable.

Run directly:  python3 tests/test_smf_query.py
or via pytest:  pytest tests/test_smf_query.py
"""

from __future__ import annotations

import io
import os
import random
import struct
import sys
import tempfile
import unittest
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mutagen.smf_query import (  # noqa: E402
    SMFScore,
    SMFParseError,
    SMFUnsupportedChannelMessage,
)


# ---------------------------------------------------------------------------
# Minimal SMF writer used by the tests
# ---------------------------------------------------------------------------


def vlq_encode(value: int) -> bytes:
    if value < 0 or value > 0x0FFFFFFF:
        raise ValueError("VLQ value out of range: %r" % value)
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


class TrackWriter:
    def __init__(self) -> None:
        self.body = bytearray()
        self.label_offsets: dict = {}

    def _emit(self, delta: int, payload: bytes, label: str | None = None) -> None:
        self.body += vlq_encode(delta)
        status_offset_in_body = len(self.body)
        self.body += payload
        if label is not None:
            self.label_offsets[label] = status_offset_in_body

    def note_on(self, delta, channel, note, velocity, label=None):
        self._emit(delta, bytes([0x90 | (channel & 0x0F), note & 0x7F,
                                 velocity & 0x7F]), label)

    def note_off(self, delta, channel, note, velocity=0, label=None):
        self._emit(delta, bytes([0x80 | (channel & 0x0F), note & 0x7F,
                                 velocity & 0x7F]), label)

    def program(self, delta, channel, program_number, label=None):
        self._emit(delta, bytes([0xC0 | (channel & 0x0F),
                                program_number & 0x7F]), label)

    def cc64(self, delta, channel, value, label=None):
        self._emit(delta, bytes([0xB0 | (channel & 0x0F), 64,
                                 value & 0x7F]), label)

    def cc_other(self, delta, channel, controller, value, label=None):
        self._emit(delta, bytes([0xB0 | (channel & 0x0F), controller & 0x7F,
                                 value & 0x7F]), label)

    def pitch_bend(self, delta, channel, value, label=None):
        self._emit(delta, bytes([0xE0 | (channel & 0x0F),
                                 value & 0x7F, (value >> 7) & 0x7F]), label)

    def poly_aftertouch(self, delta, channel, note, value, label=None):
        self._emit(delta, bytes([0xA0 | (channel & 0x0F), note & 0x7F,
                                 value & 0x7F]), label)

    def channel_aftertouch(self, delta, channel, value, label=None):
        self._emit(delta, bytes([0xD0 | (channel & 0x0F), value & 0x7F]), label)

    def meta(self, delta, meta_type, payload, label=None):
        self._emit(delta, b"\xFF" + bytes([meta_type])
                   + vlq_encode(len(payload)) + payload, label)

    def tempo(self, delta, us_per_quarter, label=None):
        self.meta(delta, 0x51, int(us_per_quarter).to_bytes(3, "big"), label)

    def track_name(self, delta, name):
        self.meta(delta, 0x03, name.encode("utf-8"))

    def end_of_track(self, delta=0):
        self._emit(delta, b"\xFF\x2F\x00")

    def raw(self, delta, payload, label=None):
        self._emit(delta, payload, label)

    def bytes(self) -> bytes:
        return bytes(self.body)


class FileWriter:
    def __init__(self, fmt: int = 1, ppq: int = 480,
                 declared_tracks: int | None = None) -> None:
        self.fmt = fmt
        self.ppq = ppq
        self.declared_tracks = declared_tracks
        self.tracks: list[TrackWriter] = []
        self.label_abs: dict[str, int] = {}

    def add_track(self) -> TrackWriter:
        track = TrackWriter()
        self.tracks.append(track)
        return track

    def build(self) -> bytes:
        ntrks = len(self.tracks) if self.declared_tracks is None \
            else self.declared_tracks
        out = bytearray(
            b"MThd" + struct.pack(">IHHH", 6, self.fmt, ntrks, self.ppq)
        )
        for track_index, track in enumerate(self.tracks):
            chunk_start = len(out)
            body = track.bytes()
            out += b"MTrk" + struct.pack(">I", len(body)) + body
            data_start = chunk_start + 8
            for label, offset_in_body in track.label_offsets.items():
                self.label_abs["%d:%s" % (track_index, label)] = (
                    data_start + offset_in_body
                )
        return bytes(out)


# ---------------------------------------------------------------------------
# Independent reference model (test-side oracle)
# ---------------------------------------------------------------------------

# Spec event tuple: (tick, track, seq, kind, channel, a, b)
# kind in {"on","off","prog","cc64"}; tempo events tracked separately.


def spec_global_events(track_specs, ppq: int):
    """Turn per-track steps into globally ordered events.

    Step tuple convention: ``(kind, delta, channel, a, b)`` where kind is
    one of ``"on"``/``"off"``/``"prog"``/``"cc64"``/``"tempo"``.
    Returns ``(channel_events, tempo_points)`` with channel events sorted by
    ``(tick, track, seq)`` and press ids assigned in global order.
    """
    channel_events = []
    tempo_points = []
    for track_index, steps in enumerate(track_specs):
        tick = 0
        seq = 0
        for kind, delta, ch, a, b in steps:
            tick += delta
            if kind == "tempo":
                if track_index == 0:
                    tempo_points.append((tick, a))
                continue
            if kind == "cc64":
                # Spec step stores the pedal value in ``a``; the canonical
                # event record uses data_a=controller(64), data_b=value.
                channel_events.append(
                    [tick, track_index, seq, kind, ch, 64, a, 0]
                )
            else:
                channel_events.append(
                    [tick, track_index, seq, kind, ch, a, b, 0]
                )
            seq += 1
    channel_events.sort(key=lambda e: (e[0], e[1], e[2]))
    press_id = 0
    for ev in channel_events:
        if ev[3] == "on" and ev[6] > 0:
            press_id += 1
            ev[7] = press_id
    return channel_events, tempo_points


def ref_tick_to_us(tick, ppq, tempo_points):
    """Independent exact timing: integrate tempo segments."""
    tempo_points = sorted(tempo_points)
    t = 0
    us = Fraction(0)
    cur_tempo = 500000
    cur_tick = 0
    for tt, q in tempo_points:
        if tt > tick:
            break
        us += Fraction(tt - cur_tick, ppq) * cur_tempo
        cur_tick = tt
        cur_tempo = q
    us += Fraction(tick - cur_tick, ppq) * cur_tempo
    return us


class RefState:
    def __init__(self):
        self.programs = [0] * 16
        self.pedals = [False] * 16
        self.notes = []  # dicts in onset order

    def apply(self, ev):
        tick, track, seq, kind, ch, a, b, pid = ev
        if kind == "on":
            if b == 0:
                self._release(ch, a)
            else:
                self.notes.append(dict(pid=pid, ch=ch, pitch=a, vel=b,
                                       prog=self.programs[ch], held=True,
                                       tick=tick, track=track))
        elif kind == "off":
            self._release(ch, a)
        elif kind == "prog":
            self.programs[ch] = a
        elif kind == "cc64":
            down = b >= 64
            was = self.pedals[ch]
            self.pedals[ch] = down
            if was and not down:
                self.notes = [n for n in self.notes
                              if not (n["ch"] == ch and not n["held"])]

    def _release(self, ch, pitch):
        for n in self.notes:
            if n["ch"] == ch and n["pitch"] == pitch and n["held"]:
                if self.pedals[ch]:
                    n["held"] = False
                else:
                    self.notes.remove(n)
                return


def reference_query(channel_events, tempo_points, ppq, start, end):
    state = RefState()
    for ev in channel_events:
        if ev[0] < start:
            state.apply(ev)
        else:
            break
    start_us = ref_tick_to_us(start, ppq, tempo_points)
    out = []
    for ev in channel_events:
        t = ev[0]
        if start <= t < end:
            abs_us = ref_tick_to_us(t, ppq, tempo_points)
            out.append((ev, abs_us - start_us))
    notes = [(n["pid"], n["ch"], n["pitch"], n["vel"], n["prog"],
              n["held"], n["tick"], n["track"]) for n in state.notes]
    return {
        "programs": tuple(state.programs),
        "pedals": tuple(state.pedals),
        "notes": notes,
        "events": out,
        "start_us": start_us,
        "end_us": ref_tick_to_us(end, ppq, tempo_points),
    }


def assert_query_matches(testcase: unittest.TestCase, score: SMFScore,
                         ref, start: int, end: int) -> object:
    result = score.query(start, end)
    testcase.assertEqual(tuple(result.state.programs), ref["programs"],
                        "programs mismatch at [%d,%d)" % (start, end))
    testcase.assertEqual(tuple(result.state.pedals), ref["pedals"],
                        "pedals mismatch at [%d,%d)" % (start, end))
    got_notes = [
        (n.press_id, n.channel, n.note, n.velocity, n.program,
         n.held, n.start_tick, n.track)
        for n in result.state.notes
    ]
    testcase.assertEqual(got_notes, ref["notes"],
                        "notes mismatch at [%d,%d)" % (start, end))
    testcase.assertEqual(len(result.events), len(ref["events"]),
                         "event count mismatch at [%d,%d)" % (start, end))
    for got, (ev, rel_us) in zip(result.events, ref["events"]):
        tick, track, seq, kind, ch, a, b, pid = ev
        testcase.assertEqual(got.tick, tick)
        testcase.assertEqual(got.track, track)
        testcase.assertEqual(got.sequence, seq)
        testcase.assertEqual(got.channel, ch)
        testcase.assertEqual(got.time_us, rel_us,
                             "time mismatch tick=%d at query [%d,%d): %r != %r"
                             % (tick, start, end, got.time_us, rel_us))
        expected_kind = {"on": "note_on", "off": "note_off",
                         "prog": "program_change", "cc64": "control_change"}[kind]
        testcase.assertEqual(got.kind, expected_kind)
        if kind in ("on", "off"):
            testcase.assertEqual(got.note, a)
            testcase.assertEqual(got.velocity, b)
        elif kind == "prog":
            testcase.assertEqual(got.program, a)
        else:
            testcase.assertEqual(got.controller, 64)
            testcase.assertEqual(got.value, b)
    testcase.assertEqual(result.start_time_us, ref["start_us"])
    testcase.assertEqual(result.end_time_us, ref["end_us"])
    return result


# ---------------------------------------------------------------------------
# Hand-crafted semantic tests
# ---------------------------------------------------------------------------


class TestBasicTimingAndBoundaries(unittest.TestCase):
    def build_score(self, **kw):
        fb = FileWriter(fmt=kw.pop("fmt", 1), ppq=480)
        t0 = fb.add_track()
        t0.tempo(0, 500000, label="tempo0")
        t0.end_of_track()
        t1 = fb.add_track()
        t1.program(0, 0, 7, label="prog0")
        t1.note_on(0, 0, 60, 100, label="on0")
        t1.note_off(240, 0, 60, 0, label="off240")
        t1.note_on(1, 0, 62, 80, label="on1")  # tick 241
        t1.end_of_track(0)
        data = fb.build()
        return SMFScore.load(data, **kw), fb, data

    def test_default_tempo_fractional_and_boundary(self):
        score, fb, data = self.build_score()
        self.assertEqual(score.ppq, 480)
        self.assertEqual(score.format, 1)
        # Window starting one tick before the tick-241 note: that note is
        # exactly one tick after the start, i.e. 500000/480 us (a rational
        # with a non-integer microsecond part).
        r = score.query(240, 242)
        ev240 = [e for e in r.events if e.tick == 240][0]
        ev241 = [e for e in r.events if e.tick == 241][0]
        self.assertEqual(ev240.time_us, Fraction(0))
        self.assertEqual(ev241.time_us, Fraction(500000, 480))
        self.assertEqual(ev241.time_us, Fraction(6250, 6))
        self.assertAlmostEqual(ev241.time_us_float, 1041.6666666666667,
                               places=6)
        # event at tick 240 relative to query start 0 -> exactly 250000 us
        r0 = score.query(0, 241)
        off_ev = [e for e in r0.events if e.kind == "note_off"][0]
        self.assertEqual(off_ev.time_us, Fraction(250000))
        # bytes source and file-like source agree
        self.assertEqual(SMFScore.load(data).event_count, score.event_count)
        self.assertEqual(SMFScore.load(io.BytesIO(data)).event_count,
                         score.event_count)

    def test_start_tick_events_excluded_from_snapshot(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t1 = fb.add_track()
        t1.program(100, 0, 5, label="p")
        t1.cc64(0, 0, 127, label="ped")      # same tick 100
        t1.note_on(0, 0, 60, 90, label="n")  # same tick 100
        t1.end_of_track()
        score = SMFScore.load(fb.build())

        at_start = score.query(100, 200)
        self.assertEqual(at_start.state.programs[0], 0)
        self.assertFalse(at_start.state.pedals[0])
        self.assertEqual(len(at_start.state.notes), 0)
        # all three start-tick events appear, in file/within order
        self.assertEqual([(e.kind, e.program, e.controller, e.value,
                           e.note, e.velocity) for e in at_start.events],
                         [("program_change", 5, None, None, None, None),
                          ("control_change", None, 64, 127, None, None),
                          ("note_on", None, None, None, 60, 90)])
        self.assertTrue(all(e.time_us == 0 for e in at_start.events))

        after = score.query(101, 200)
        self.assertEqual(after.state.programs[0], 5)
        self.assertTrue(after.state.pedals[0])
        self.assertEqual(len(after.state.notes), 1)
        note = after.state.notes[0]
        self.assertEqual((note.press_id, note.channel, note.note,
                          note.velocity, note.program, note.held),
                         (1, 0, 60, 90, 5, True))
        self.assertEqual(after.events, ())

        # empty interval exactly at start tick
        empty = score.query(100, 100)
        self.assertEqual(empty.events, ())
        self.assertEqual(empty.state.programs[0], 0)

    def test_tempo_change_at_query_start_uses_new_tempo(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track()
        t0.tempo(0, 500000)
        t0.tempo(480, 250000, label="fast")  # at tick 480: 250000 us/q
        t0.end_of_track()
        t1 = fb.add_track()
        t1.note_on(480, 0, 60, 100)   # tick 480
        t1.note_off(480, 0, 60)        # tick 960
        t1.end_of_track()
        score = SMFScore.load(fb.build())
        # absolute time at 480 under old tempo = 500000 us
        self.assertEqual(score.tick_to_us(480), Fraction(500000))
        # at 960: 500000 + 480*250000/480 = 750000
        self.assertEqual(score.tick_to_us(960), Fraction(750000))
        r = score.query(480, 961)
        self.assertEqual(r.start_time_us, Fraction(500000))
        ons = [e for e in r.events if e.kind == "note_on"][0]
        off = [e for e in r.events if e.kind == "note_off"][0]
        self.assertEqual(ons.time_us, Fraction(0))
        self.assertEqual(off.time_us, Fraction(250000))
        # query starting before the change still integrates both segments
        r2 = score.query(0, 961)
        off2 = [e for e in r2.events if e.kind == "note_off"][0]
        self.assertEqual(off2.time_us, Fraction(750000))

    def test_tempo_event_at_tick_zero_overrides_default(self):
        fb = FileWriter(fmt=0, ppq=480)
        t = fb.add_track()
        t.tempo(0, 300000)
        t.note_on(0, 0, 60, 100)
        t.note_off(480, 0, 60)
        t.end_of_track()
        score = SMFScore.load(fb.build())
        r = score.query(0, 481)
        off = [e for e in r.events if e.kind == "note_off"][0]
        self.assertEqual(off.time_us, Fraction(300000))
        self.assertEqual(score.length_seconds, 0.3)


class TestPedalAndPresses(unittest.TestCase):
    def _pedal_scenario(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t = fb.add_track()
        t.program(0, 0, 10)                 # tick 0
        t.note_on(100, 0, 60, 90, label="A_on")   # tick 100 A
        t.cc64(100, 0, 127)                 # tick 200 pedal down
        t.note_off(100, 0, 60, 0, label="A_off")  # tick 300 release A
        t.note_on(100, 0, 60, 80, label="B_on")   # tick 400 B
        t.note_off(100, 0, 60, 0, label="B_off")   # tick 500 release B
        t.cc64(100, 0, 0, label="ped_up")   # tick 600 lift
        t.end_of_track()
        return SMFScore.load(fb.build())

    def test_pedal_sustains_released_keys_and_lift_purges(self):
        score = self._pedal_scenario()

        def notes_at(tick):
            return score.query(tick, tick).state.notes

        at250 = notes_at(250)
        self.assertEqual([(n.press_id, n.held, n.velocity, n.program)
                          for n in at250], [(1, True, 90, 10)])
        self.assertTrue(score.query(250, 251).state.pedals[0])

        at350 = notes_at(350)
        self.assertEqual([(n.press_id, n.held) for n in at350], [(1, False)])
        self.assertTrue(at350[0].sustained_by_pedal)

        at450 = notes_at(450)
        self.assertEqual([(n.press_id, n.held, n.velocity) for n in at450],
                         [(1, False, 90), (2, True, 80)])

        at550 = notes_at(550)
        self.assertEqual([(n.press_id, n.held) for n in at550],
                         [(1, False), (2, False)])

        at650 = notes_at(650)
        self.assertEqual(at650, ())
        self.assertFalse(score.query(650, 651).state.pedals[0])

        # Queries are direction independent and repeatable.
        q1 = score.query(450, 460)
        q2 = score.query(100, 700)
        q3 = score.query(450, 460)
        self.assertEqual(q1.state.notes, q3.state.notes)
        # A_on, pedal down, A_off, B_on, B_off, pedal up = 6 events at
        # ticks 100..600 (the tick-0 program is outside the range).
        self.assertEqual(len(q2.events), 6)
        self.assertEqual([e.tick for e in q2.events],
                         [100, 200, 300, 400, 500, 600])

    def test_cc64_threshold_64(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t = fb.add_track()
        t.note_on(0, 0, 60, 100)
        t.cc64(10, 0, 63)   # stays up
        t.note_off(10, 0, 60)  # tick 20: pedal up -> removed immediately
        t.note_on(10, 0, 60, 100)  # tick 30
        t.cc64(10, 0, 64)   # tick 40 -> down
        t.note_off(10, 0, 60)  # tick 50 -> sustained, held=False
        t.cc64(10, 0, 127)  # tick 60 still down
        t.cc64(10, 0, 63)   # tick 70 -> up -> purge
        t.end_of_track()
        score = SMFScore.load(fb.build())
        self.assertEqual(len(score.query(25, 25).state.notes), 0)
        self.assertFalse(score.query(35, 35).state.pedals[0])
        self.assertTrue(score.query(45, 45).state.pedals[0])
        n55 = score.query(55, 55).state.notes
        self.assertEqual(len(n55), 1)
        self.assertFalse(n55[0].held)
        self.assertEqual(len(score.query(75, 75).state.notes), 0)

    def test_overlapping_same_pitch_releases_earliest_held(self):
        fb = FileWriter(fmt=0, ppq=480)
        t = fb.add_track()
        t.tempo(0, 500000)
        t.note_on(0, 3, 72, 10)    # id1
        t.note_on(10, 3, 72, 20)   # id2 same ch/pitch
        t.note_off(10, 3, 72)      # tick20 releases earliest held -> id1
        t.note_off(10, 3, 72)      # tick30 releases id2
        t.note_off(10, 3, 72)      # tick40 no press -> no-op
        t.end_of_track()
        score = SMFScore.load(fb.build())
        n15 = score.query(15, 15).state.notes
        self.assertEqual([n.press_id for n in n15], [1, 2])
        n25 = score.query(25, 25).state.notes
        self.assertEqual([(n.press_id, n.velocity) for n in n25], [(2, 20)])
        self.assertEqual(score.query(35, 35).state.notes, ())
        self.assertEqual(score.query(45, 45).state.notes, ())

    def test_zero_velocity_note_on_is_end(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t = fb.add_track()
        t.note_on(0, 0, 60, 100)
        t.note_on(100, 0, 60, 0)   # zero vel release at tick 100
        t.end_of_track()
        score = SMFScore.load(fb.build())
        self.assertEqual(len(score.query(50, 50).state.notes), 1)
        self.assertEqual(score.query(150, 150).state.notes, ())
        ev = score.query(100, 101).events[0]
        self.assertEqual(ev.kind, "note_on")
        self.assertEqual(ev.velocity, 0)
        self.assertTrue(ev.is_note_end)
        self.assertFalse(ev.is_note_start)

    def test_program_captured_at_onset_only(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t = fb.add_track()
        t.program(0, 0, 7)
        t.note_on(0, 0, 60, 100)          # captures program 7
        t.program(100, 0, 20)             # switch to 20 at tick 100
        t.note_on(100, 0, 62, 100)        # captures 20 at tick 200
        t.end_of_track()
        score = SMFScore.load(fb.build())
        notes = score.query(250, 250).state.notes
        self.assertEqual([(n.note, n.program) for n in notes],
                         [(60, 7), (62, 20)])
        self.assertEqual(score.query(150, 150).state.programs[0], 20)


class TestOrderingAcrossTracks(unittest.TestCase):
    def test_same_tick_track_order_and_within_order(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track()  # first track = tempo track
        t0.tempo(0, 500000)
        t0.end_of_track()
        t1 = fb.add_track()  # second MTrk
        t1.program(0, 0, 11)
        t1.note_on(0, 0, 60, 100)       # tick 0 press
        # at tick 100, within t1: pedal down THEN note off (delta 0 twice)
        t1.cc64(100, 0, 127, label="ped_down")  # absolute tick 100
        t1.note_off(0, 0, 60, label="off_after_ped")  # still tick 100
        t1.end_of_track()
        t2 = fb.add_track()  # third MTrk
        t2.program(0, 1, 22)                 # tick 0
        t2.cc64(100, 1, 127, label="t2_ped")  # tick 100, channel 1
        t2.end_of_track()
        score = SMFScore.load(fb.build())

        r = score.query(100, 101)

        def data_summary(e):
            if e.kind == "control_change":
                return (e.controller, e.value)
            if e.kind == "note_off":
                return (None, e.velocity)
            return (None, None)

        order = [(e.track, e.kind, e.channel) + data_summary(e)
                 for e in r.events]
        # track 1 events first (cc64 then note_off by within-track order),
        # then track 2's tick-100 cc64 (its program is at tick 0).
        self.assertEqual(order, [
            (1, "control_change", 0, 64, 127),
            (1, "note_off", 0, None, 0),
            (2, "control_change", 1, 64, 127),
        ])
        # Within-track channel sequence ordinals are preserved too:
        # t1: program=0, note_on=1 (tick 0), cc=2, off=3 (tick 100);
        # t2: program=0 (tick 0), cc=1 (tick 100).
        self.assertEqual([e.sequence for e in r.events], [2, 3, 1])
        # At tick 101: ch0 note was released after pedal down in global
        # order -> still sounding, held=False; ch0 pedal down.
        s = score.query(101, 101).state
        self.assertTrue(s.pedals[0])
        self.assertEqual(len(s.notes), 1)
        self.assertEqual((s.notes[0].channel, s.notes[0].held), (0, False))
        self.assertTrue(s.pedals[1])
        self.assertEqual(s.programs[1], 22)

    def test_cross_track_noteoff_before_pedal_same_tick_removes(self):
        # Track order decides: t1 note-off at tick 100 precedes t2 pedal
        # down at tick 100 -> the note is released with pedal still up.
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t1 = fb.add_track()
        t1.note_on(0, 0, 60, 100)
        t1.note_off(100, 0, 60, label="off")   # tick 100
        t1.end_of_track()
        t2 = fb.add_track()
        t2.cc64(100, 0, 127, label="ped")      # tick 100, later track
        t2.end_of_track()
        score = SMFScore.load(fb.build())
        s = score.query(101, 101).state
        self.assertEqual(s.notes, ())
        self.assertTrue(s.pedals[0])


class TestErrorsAndRecovery(unittest.TestCase):
    def _good_file(self, path):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t = fb.add_track()
        t.program(0, 0, 4)
        t.note_on(0, 0, 60, 100)
        t.note_off(120, 0, 60)
        t.end_of_track()
        with open(path, "wb") as fh:
            fh.write(fb.build())

    def _load_bytes_expect_issue(self, data, code, track=None, offset=None):
        with self.assertRaises(SMFParseError) as cm:
            SMFScore.load(data)
        err = cm.exception
        self.assertTrue(err.issues)
        issue = err.issue
        self.assertEqual(issue.code, code, str(issue))
        if track is not None:
            self.assertEqual(issue.track, track, str(issue))
        if offset is not None:
            self.assertEqual(issue.offset, offset,
                             "expected offset %d; %s" % (offset, issue))
        self.assertIn("offset", str(err))
        return err

    def test_not_midi(self):
        self._load_bytes_expect_issue(b"not a midi file at all", "not_midi",
                                      offset=0)

    def test_bad_header_length(self):
        data = b"MThd" + struct.pack(">I", 4) + b"\x00\x01\x00\x01"
        self._load_bytes_expect_issue(data, "bad_header_length", offset=4)

    def test_unsupported_format(self):
        data = b"MThd" + struct.pack(">IHHH", 6, 2, 1, 480)
        self._load_bytes_expect_issue(data, "unsupported_format", offset=8)

    def test_smpte_division_rejected(self):
        data = b"MThd" + struct.pack(">IHHH", 6, 1, 1, 0xE250)
        self._load_bytes_expect_issue(data, "unsupported_timing", offset=12)

    def test_truncated_declared_track(self):
        # Header (14 bytes) + MTrk header claiming 100 data bytes, but only
        # 10 data bytes are present.
        body = b"\x00\x90\x3c\x64" * 2 + b"\x00" * 2
        data = b"MThd" + struct.pack(">IHHH", 6, 1, 1, 480)
        data += b"MTrk" + struct.pack(">I", 100) + body
        err = self._load_bytes_expect_issue(
            data, "truncated_track", track=0, offset=len(data))
        self.assertEqual(err.issue.detail and True, True)

    def test_event_past_track_boundary_missing_data(self):
        # Chunk length 3: delta=0, status 0x90, one data byte; the second
        # data byte is past the track end.
        body = b"\x00\x90\x3c"
        data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        data += b"MTrk" + struct.pack(">I", len(body)) + body
        # track data starts at 14 + 8 = 22; end = 25; missing byte at 25
        self._load_bytes_expect_issue(data, "event_beyond_track",
                                      track=0, offset=25)

    def test_vlq_truncated(self):
        body = b"\x81"  # continuation bit set, no terminator
        data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        data += b"MTrk" + struct.pack(">I", len(body)) + body
        self._load_bytes_expect_issue(data, "vlq_truncated",
                                      track=0, offset=23)

    def test_vlq_longer_than_four_bytes(self):
        # Five-byte VLQ: 80 80 80 80 00 (the 5th byte terminates).
        body = b"\x80\x80\x80\x80\x00\x00"
        data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        data += b"MTrk" + struct.pack(">I", len(body)) + body
        # data start 22; fifth VLQ byte at 22+4 = 26
        self._load_bytes_expect_issue(data, "vlq_too_long",
                                      track=0, offset=26)

    def test_missing_running_status(self):
        body = b"\x00\x3c"  # delta 0 then orphan data byte
        data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        data += b"MTrk" + struct.pack(">I", len(body)) + body
        self._load_bytes_expect_issue(data, "missing_running_status",
                                      track=0, offset=23)

    def test_invalid_status_byte(self):
        body = b"\x00\xf1"  # delta 0 then 0xF1
        data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        data += b"MTrk" + struct.pack(">I", len(body)) + body
        self._load_bytes_expect_issue(data, "invalid_status",
                                      track=0, offset=23)

    def test_bad_file_then_good_file_in_same_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "good.mid")
            self._good_file(good)
            bad = os.path.join(tmp, "bad.mid")
            with open(bad, "wb") as fh:
                fh.write(b"MThd" + struct.pack(">IHHH", 6, 1, 1, 480)
                         + b"MTrk" + struct.pack(">I", 999) + b"\x00")
            for _ in range(3):
                with self.assertRaises(SMFParseError):
                    SMFScore.load(bad)
                score = SMFScore.load(good)
                r = score.query(0, 121)
                self.assertEqual(len(r.events), 3)  # prog, on, off
                self.assertEqual(r.state.programs[0], 0)
                r2 = score.query(130, 200)
                self.assertEqual(r2.state.programs[0], 4)
                self.assertEqual(len(r2.state.notes), 0)

    def test_parse_error_carries_multiple_issues_api_aliases(self):
        data = b"xxxx"
        try:
            SMFScore.load(data)
        except SMFParseError as exc:
            self.assertIs(exc.issues, exc.errors)
            self.assertEqual(exc.offset, exc.issue.offset)
            self.assertIsNone(exc.track)
        else:  # pragma: no cover
            self.fail("expected SMFParseError")


class TestUnsupportedMessages(unittest.TestCase):
    def test_pitch_bend_reported_with_position_and_track(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t = fb.add_track()
        t.note_on(0, 0, 60, 100, label="on")
        t.pitch_bend(10, 0, 8192, label="bend")
        t.end_of_track()
        data = fb.build()
        with self.assertRaises(SMFUnsupportedChannelMessage) as cm:
            SMFScore.load(data)
        reports = cm.exception.reports
        self.assertEqual(len(reports), 1)
        rep = reports[0]
        self.assertEqual(rep.code, "pitch_bend")
        self.assertEqual(rep.track, 1)
        self.assertEqual(rep.channel, 0)
        self.assertEqual(rep.offset, fb.label_abs["1:bend"])
        self.assertIn("支持", str(rep))
        self.assertIn("pitch_bend", str(rep))
        # The aggregate exception also carries the position/track in text.
        self.assertIn("byte offset", str(cm.exception))
        self.assertIn("track 1", str(cm.exception))

        # skip policy: loads, reports retained, unsupported event excluded
        score = SMFScore.load(data, on_unsupported="skip")
        self.assertEqual(len(score.unsupported), 1)
        r = score.query(0, 1000)
        self.assertEqual([e.kind for e in r.events], ["note_on"])

    def test_aftertouch_and_other_cc_reported(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track(); t0.tempo(0, 500000); t0.end_of_track()
        t = fb.add_track()
        t.poly_aftertouch(0, 0, 60, 80, label="poly")
        t.channel_aftertouch(1, 0, 90, label="chan")
        t.cc_other(1, 0, 7, 100, label="vol")
        t.end_of_track()
        with self.assertRaises(SMFUnsupportedChannelMessage) as cm:
            SMFScore.load(fb.build())
        codes = sorted(r.code for r in cm.exception.reports)
        self.assertEqual(codes, ["channel_aftertouch",
                                 "polyphonic_aftertouch",
                                 "unsupported_controller"])

    def test_invalid_policy_rejected(self):
        with self.assertRaises(ValueError):
            SMFScore.load(b"", on_unsupported="bogus")


class TestRandomizedDifferential(unittest.TestCase):
    def _random_scenario(self, rng, fmt):
        if fmt == 0:
            track_specs = [[("tempo", 0, None, rng.choice(
                [300000, 500000, 600000, 900000]), None)]]
        else:
            n_tracks = rng.randint(2, 5)
            track_specs = []
            t0 = [("tempo", 0, None, rng.choice([250000, 500000, 750000]),
                   None)]
            for _ in range(rng.randint(1, 6)):
                t0.append(("tempo", rng.randint(1, 400), None,
                           rng.choice([200000, 333333, 500000, 800000]), None))
            track_specs.append(t0)
            for _ in range(n_tracks - 1):
                track_specs.append([])
        for ti, spec in enumerate(track_specs):
            if ti == 0 and fmt == 1 and rng.random() < 0.5:
                # occasionally put a channel event in the tempo track too
                spec.append(("prog", rng.randint(0, 50), rng.randint(0, 15),
                             rng.randint(0, 127), None))
            n_steps = rng.randint(20, 120)
            active = {}
            for _ in range(n_steps):
                delta = rng.randint(0, 300)
                ch = rng.randint(0, 3)
                roll = rng.random()
                if roll < 0.45:
                    note = rng.randint(48, 84)
                    vel = rng.randint(1, 127)
                    spec.append(("on", delta, ch, note, vel))
                    active[(ch, note)] = active.get((ch, note), 0) + 1
                elif roll < 0.7:
                    note = rng.randint(48, 84)
                    spec.append(("off", delta, ch, note, rng.choice([0, 64])))
                    if active.get((ch, note)):
                        active[(ch, note)] -= 1
                elif roll < 0.82:
                    spec.append(("prog", delta, ch, rng.randint(0, 127), None))
                elif roll < 0.94:
                    spec.append(("cc64", delta, ch,
                                 rng.choice([0, 1, 63, 64, 100, 127]), None))
                else:
                    spec.append(("on", delta, ch, rng.randint(48, 84), 0))
            # tail EOT delta handled by writer separately
        return track_specs

    def _write_spec(self, track_specs, fmt, ppq=480):
        fb = FileWriter(fmt=fmt, ppq=ppq)
        for spec in track_specs:
            tw = fb.add_track()
            for kind, delta, ch, a, b in spec:
                if kind == "tempo":
                    tw.tempo(delta, a)
                elif kind == "on":
                    tw.note_on(delta, ch, a, b)
                elif kind == "off":
                    tw.note_off(delta, ch, a, b)
                elif kind == "prog":
                    tw.program(delta, ch, a)
                elif kind == "cc64":
                    tw.cc64(delta, ch, a, b)
            tw.end_of_track()
        return fb.build()

    def test_random_scenarios_match_oracle(self):
        rng = random.Random(20261209)
        for trial in range(40):
            fmt = rng.choice([0, 1])
            ppq = rng.choice([96, 120, 240, 480, 960])
            specs = self._random_scenario(rng, fmt)
            data = self._write_spec(specs, fmt, ppq)
            events, tempos = spec_global_events(specs, ppq)
            score = SMFScore.load(data)
            # Also exercise tiny checkpoint intervals so query reconstruction
            # repeatedly jumps between many checkpoints (not just cp0).
            score_many_cp = SMFScore.load(
                data, checkpoint_every=rng.choice([1, 2, 3, 7, 16]))
            max_tick = max((e[0] for e in events), default=0) + 500
            # A mix of boundary-aligned and arbitrary queries, including
            # backward jumps.
            tick_points = sorted({e[0] for e in events})
            queries = []
            for _ in range(12):
                if tick_points and rng.random() < 0.6:
                    start = rng.choice(tick_points)
                else:
                    start = rng.randint(0, max_tick)
                end = start + rng.randint(0, 400)
                if end > max_tick + 200:
                    end = start
                queries.append((start, end))
            queries.extend([(0, max_tick + 100), (max_tick, max_tick + 100)])
            for start, end in queries:
                ref = reference_query(events, tempos, ppq, start, end)
                assert_query_matches(self, score, ref, start, end)
                assert_query_matches(self, score_many_cp, ref, start, end)
            # Repeat a backward query to confirm no cursor state.
            if queries:
                s0, e0 = queries[0]
                r1 = score.query(s0, e0)
                r2 = score.query(s0, e0)
                self.assertEqual(r1.events, r2.events)
                rm1 = score_many_cp.query(s0, e0)
                rm2 = score_many_cp.query(s0, e0)
                self.assertEqual(rm1.events, rm2.events)

    def test_against_mido_if_available(self):
        try:
            import mido  # noqa: F401
        except ImportError:
            self.skipTest("mido not available")
        import mido
        rng = random.Random(4242)
        for trial in range(10):
            fmt = rng.choice([0, 1])
            specs = self._random_scenario(rng, fmt)
            data = self._write_spec(specs, fmt)
            score = SMFScore.load(data)
            mf = mido.MidiFile(file=io.BytesIO(data))
            self.assertEqual(mf.type, fmt)
            self.assertEqual(mf.ticks_per_beat, score.ppq)
            mido_events = []
            for track_index, track in enumerate(mf.tracks):
                tick = 0
                seq = 0
                for msg in track:
                    tick += msg.time
                    if msg.type == "note_on":
                        mido_events.append((tick, track_index, seq, "on",
                                            msg.channel, msg.note, msg.velocity))
                        seq += 1
                    elif msg.type == "note_off":
                        mido_events.append((tick, track_index, seq, "off",
                                            msg.channel, msg.note, msg.velocity))
                        seq += 1
                    elif msg.type == "program_change":
                        mido_events.append((tick, track_index, seq, "prog",
                                            msg.channel, msg.program, 0))
                        seq += 1
                    elif msg.type == "control_change" and msg.control == 64:
                        mido_events.append((tick, track_index, seq, "cc64",
                                            msg.channel, 64, msg.value))
                        seq += 1
            mido_events.sort(key=lambda e: (e[0], e[1], e[2]))
            all_result = score.query(0, score.total_ticks + 1)
            self.assertEqual(len(all_result.events), len(mido_events))
            for got, exp in zip(all_result.events, mido_events):
                t, tr, sq, kind, ch, a, b = exp
                self.assertEqual((got.tick, got.track, got.sequence,
                                   got.channel), (t, tr, sq, ch))
                self.assertEqual(got.kind,
                                 {"on": "note_on", "off": "note_off",
                                  "prog": "program_change",
                                  "cc64": "control_change"}[kind])
                if kind in ("on", "off"):
                    self.assertEqual(got.note, a)
                    self.assertEqual(got.velocity, b)
                elif kind == "prog":
                    self.assertEqual(got.program, a)
                else:
                    self.assertEqual(got.controller, a)
                    self.assertEqual(got.value, b)


class TestAdvancedParsing(unittest.TestCase):
    def test_running_status_and_sysex(self):
        fb = FileWriter(fmt=0, ppq=480)
        t = fb.add_track()
        # Explicit note-on, then omitted-status running events.
        t.raw(0, bytes([0x90, 60, 100]))
        t.raw(0, bytes([62, 100]))          # running 0x90
        t.raw(10, bytes([0x80, 60, 0]))     # explicit note-off
        t.raw(0, bytes([62, 0]))            # running 0x80
        t.raw(0, bytes([0xC0, 5]))          # explicit program change
        t.raw(0, bytes([7]))                 # running 0xC0 (1 data byte)
        # SysEx and escape events with length prefixes must be skipped.
        t.raw(0, b"\xF0\x03\x01\x02\x03")
        t.raw(0, b"\xF7\x02\xAA\xBB")
        # A text meta event in between; running status stays valid.
        t.meta(0, 0x01, b"hello")
        t.raw(0, bytes([0xB0, 64, 127]))    # explicit CC64 down
        t.raw(0, bytes([64, 0]))            # running 0xB0 -> CC64 up
        t.end_of_track()
        score = SMFScore.load(fb.build())
        self.assertEqual(score.event_count, 8)
        r = score.query(10, 11)
        got = []
        for e in r.events:
            if e.kind in ("note_on", "note_off"):
                got.append((e.kind, e.note, e.velocity))
            elif e.kind == "program_change":
                got.append((e.kind, e.program))
            else:
                got.append((e.kind, e.controller, e.value))
        self.assertEqual(got, [
            ("note_off", 60, 0),
            ("note_off", 62, 0),
            ("program_change", 5),
            ("program_change", 7),
            ("control_change", 64, 127),
            ("control_change", 64, 0)])
        s = score.query(11, 11).state
        self.assertEqual(s.programs[0], 7)
        self.assertFalse(s.pedals[0])
        self.assertEqual(s.notes, ())

    def test_tempo_only_from_first_track_format1(self):
        fb = FileWriter(fmt=1, ppq=480)
        t0 = fb.add_track()
        t0.end_of_track()  # first track has NO tempo event
        t1 = fb.add_track()
        t1.tempo(100, 250000)  # tempo in a non-first track: must be ignored
        t1.note_on(0, 0, 60, 100)
        t1.note_off(200, 0, 60)  # tick 300 absolute
        t1.end_of_track()
        score = SMFScore.load(fb.build())
        self.assertEqual(score.tempo_map.points, ((0, 500000),))
        r = score.query(0, 301)
        off = [e for e in r.events if e.kind == "note_off"][0]
        # Default 500000 us/quarter at PPQ 480 regardless of track 1 tempo.
        self.assertEqual(off.time_us, Fraction(300 * 500000, 480))

    def test_queries_beyond_score_return_final_state(self):
        fb = FileWriter(fmt=0, ppq=480)
        t = fb.add_track()
        t.tempo(0, 500000)
        t.program(0, 0, 9)
        t.note_on(0, 0, 60, 100)
        t.end_of_track(100)  # EOT at tick 100
        score = SMFScore.load(fb.build())
        self.assertEqual(score.total_ticks, 100)
        r = score.query(10_000, 10_100)
        self.assertEqual(r.events, ())
        self.assertEqual(r.state.programs[0], 9)
        self.assertEqual(len(r.state.notes), 1)
        # end before start is a validation error
        with self.assertRaises(ValueError):
            score.query(100, 99)
        with self.assertRaises(ValueError):
            score.query(-1, 10)


class TestMutagenIntegration(unittest.TestCase):
    def test_existing_smf_still_works_and_wrapper_queries(self):
        from mutagen.smf import SMF
        path = os.path.join(ROOT, "tests", "data", "sample.mid")
        audio = SMF(path)
        self.assertAlmostEqual(audio.info.length, 127.997, delta=0.01)
        # sample.mid contains aftertouch/other CC; wrapper skips them by
        # default and reports them on the cached score.
        result = audio.query(1000, 1200)
        self.assertIsNotNone(result.state)
        self.assertTrue(hasattr(result, "events"))
        cached = audio._smf_query_cache[1]
        self.assertTrue(len(cached.unsupported) >= 30)
        # strict wrapper policy surfaces the scope error
        with self.assertRaises(SMFUnsupportedChannelMessage):
            audio.query(0, 100, on_unsupported="raise")

    def test_cli_info(self):
        import subprocess
        path = os.path.join(ROOT, "tests", "data", "sample.mid")
        env = dict(os.environ, PYTHONPATH=ROOT)
        proc = subprocess.run(
            [sys.executable, "-m", "mutagen.smf_query", path, "info",
             "--lenient"],
            capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"ppq": 480', proc.stdout)
        self.assertIn('"format": 1', proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)

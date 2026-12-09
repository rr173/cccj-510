# Copyright 2026 The Mutagen Authors
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

"""Read-only, seekable query interface for Standard MIDI Files (SMF).

This module provides :class:`SMFScore`, a read-only loader for format 0 and
format 1 Standard MIDI Files (PPQ timing only).  After loading, a score can
be queried repeatedly for any tick interval ``[start_tick, end_tick)``,
including forward and backward jumps.

Each :meth:`SMFScore.query` returns a :class:`QueryResult` containing:

* ``state`` -- the instrument (program change), sustain-pedal (CC64) and
  still-sounding-note state **immediately before the events at
  ``start_tick``**; events located exactly at the start tick are deliberately
  *not* folded into this snapshot;
* ``events`` -- the supported channel events in ``[start_tick, end_tick)`` in
  playback order (same-tick events ordered by file track order and then
  within-track order), each carrying its exact time relative to the start in
  microseconds as a :class:`fractions.Fraction` (so sub-microsecond parts are
  preserved exactly).

The modeled performance message set is deliberately small and explicit:

* note on (velocity ``0`` is treated as note end) and note off;
* program change (instrument);
* sustain pedal controller CC64 (value ``>= 64`` means pressed).

All other channel messages that can change performance (pitch bend,
aftertouch, other controllers, ...) are reported through
:class:`SMFUnsupportedChannelMessage` at load time instead of being silently
interpreted.  Meta events (text, tempo, ...) and SyEx events are ignored
except the track-0 tempo map used for timing.

The parser is strict about structural corruption and every
:class:`SMFParseError` carries structured :class:`ParseIssue` records with the
reason, the absolute byte offset in the original file and the track index when
one applies.  Loading a bad file never touches global state, so the same
process can afterwards load and query a healthy score.

The module only uses the Python standard library.
"""

from __future__ import annotations

import argparse
import os
import struct
from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

from mutagen._util import MutagenError

__all__ = [
    # Main entry points
    "SMFScore",
    "SMFQuery",
    "SMF",
    "MidiScore",
    "MIDIScore",
    "SMFSeeker",
    "MidiQuery",
    "load_score",
    "open_score",
    "load",
    "query_file",
    "error",
    # Result / state types
    "QueryResult",
    "StateSnapshot",
    "SoundingNote",
    "TimedEvent",
    "TempoMap",
    # Diagnostics / errors
    "SMFQueryError",
    "SMFParseError",
    "SMFUnsupportedChannelMessage",
    "ParseIssue",
    "UnsupportedReport",
    # Event kind constants
    "NOTE_ON",
    "NOTE_OFF",
    "PROGRAM_CHANGE",
    "SUSTAIN_CC64",
    "DEFAULT_TEMPO_US_PER_QUARTER",
    "SUSTAIN_THRESHOLD",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Internal compact event codes (stored in byte columns).
NOTE_ON = 0
NOTE_OFF = 1
PROGRAM_CHANGE = 2
SUSTAIN_CC64 = 3

_KIND_NAMES: Dict[int, str] = {
    NOTE_ON: "note_on",
    NOTE_OFF: "note_off",
    PROGRAM_CHANGE: "program_change",
    SUSTAIN_CC64: "control_change",
}

DEFAULT_TEMPO_US_PER_QUARTER = 500000  # 120 BPM
SUSTAIN_THRESHOLD = 64
MAX_VLQ_BYTES = 4
_CHECKPOINT_EVERY = 128

Source = Union[str, bytes, bytearray, memoryview, "os.PathLike[str]", Any]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParseIssue:
    """A single structural problem found while parsing an SMF file.

    Attributes:
        code: stable machine-readable code (e.g. ``"vlq_too_long"``).
        reason: human-readable description of what is wrong.
        offset: zero-based byte position in the original file where the
            problem was detected (the offending byte / first missing byte).
        track: zero-based MTrk track ordinal in file order, or ``None`` for
            file/header-level problems.
        detail: optional extra context (construct start, declared lengths...).
    """

    code: str
    reason: str
    offset: int
    track: Optional[int] = None
    detail: str = ""

    @property
    def position(self) -> int:
        """Alias for :attr:`offset`."""
        return self.offset

    @property
    def pos(self) -> int:
        """Alias for :attr:`offset`."""
        return self.offset

    def __str__(self) -> str:
        location = "文件字节偏移 %d (byte offset %d)" % (self.offset, self.offset)
        if self.track is not None:
            location += "，所属轨 track %d" % self.track
        text = "[%s] %s（%s）" % (self.code, self.reason, location)
        if self.detail:
            text += "；详情: %s" % self.detail
        return text


@dataclass(frozen=True)
class UnsupportedReport:
    """A valid channel message that is outside the supported performance set."""

    code: str
    reason: str
    offset: int
    track: Optional[int] = None
    channel: Optional[int] = None
    controller: Optional[int] = None
    note: Optional[int] = None
    value: Optional[int] = None

    @property
    def position(self) -> int:
        return self.offset

    @property
    def pos(self) -> int:
        return self.offset

    def __str__(self) -> str:
        location = "文件字节偏移 %d (byte offset %d)" % (self.offset, self.offset)
        if self.track is not None:
            location += "，所属轨 track %d" % self.track
        if self.channel is not None:
            location += "，通道 channel %d" % self.channel
        return "[%s] %s（%s）" % (self.code, self.reason, location)


class SMFQueryError(MutagenError):
    """Base class for all errors raised by the SMF query interface.

    It is both a :class:`mutagen.MutagenError` (so it fits the Mutagen
    module convention) and a plain ``Exception``.
    """


# Module-level error alias following the ``mutagen.<format>.error``
# convention used by the package's import meta-tests.
error = SMFQueryError


class SMFParseError(SMFQueryError, ValueError):
    """Raised when an SMF file is structurally corrupt or unsupported.

    The structured diagnostics are available as :attr:`issues` (and the
    alias :attr:`errors`); :attr:`issue` is the first one.
    """

    def __init__(self, issues: Union[ParseIssue, Sequence[ParseIssue]]) -> None:
        if isinstance(issues, ParseIssue):
            issues = [issues]
        self.issues: Tuple[ParseIssue, ...] = tuple(issues)
        self.errors: Tuple[ParseIssue, ...] = self.issues
        self.issue: ParseIssue = self.issues[0]
        super().__init__("; ".join(str(i) for i in self.issues))

    @property
    def offset(self) -> int:
        return self.issue.offset

    @property
    def track(self) -> Optional[int]:
        return self.issue.track


class SMFUnsupportedChannelMessage(SMFQueryError, ValueError):
    """Raised when a file contains performance-changing messages outside
    the supported scope (unless ``on_unsupported="skip"`` is used)."""

    def __init__(self, reports: Sequence[UnsupportedReport]) -> None:
        self.reports: Tuple[UnsupportedReport, ...] = tuple(reports)
        # Convenience aliases so callers can use either vocabulary.
        self.issues: Tuple[UnsupportedReport, ...] = self.reports
        self.errors: Tuple[UnsupportedReport, ...] = self.reports
        self.report: UnsupportedReport = self.reports[0]
        super().__init__(
            "发现 %d 条超出支持范围的通道消息 (unsupported channel "
            "messages)；第一条：%s" % (len(self.reports), self.report)
        )


# ---------------------------------------------------------------------------
# Public result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SoundingNote:
    """One currently sounding key press instance.

    Multiple presses of the same channel/pitch are represented by distinct
    ``press_id`` values.  ``held`` says whether the key is still physically
    pressed; when ``False`` the note was released while the sustain pedal was
    down and is still ringing until the pedal is lifted.
    """

    press_id: int
    channel: int
    note: int
    velocity: int
    program: int
    held: bool
    start_tick: int
    track: int

    @property
    def pitch(self) -> int:
        """Alias for :attr:`note`."""
        return self.note

    @property
    def is_held(self) -> bool:
        return self.held

    @property
    def sustained_by_pedal(self) -> bool:
        return not self.held


@dataclass(frozen=True)
class StateSnapshot:
    """The performance state immediately before a query start tick.

    ``programs`` and ``pedals`` are 16-tuples indexed by MIDI channel
    (0..15).  Instruments that were never switched are ``0``; the sustain
    pedal starts raised (``False``).
    """

    programs: Tuple[int, ...]
    pedals: Tuple[bool, ...]
    notes: Tuple[SoundingNote, ...]

    @property
    def pedal(self) -> Tuple[bool, ...]:
        """Alias for :attr:`pedals`."""
        return self.pedals

    @property
    def pedal_mask(self) -> int:
        mask = 0
        for ch, down in enumerate(self.pedals):
            if down:
                mask |= 1 << ch
        return mask

    def program_for(self, channel: int) -> int:
        return self.programs[channel]

    def pedal_is_down(self, channel: int) -> bool:
        return self.pedals[channel]

    def notes_on(self, channel: int, pitch: Optional[int] = None) -> Tuple[SoundingNote, ...]:
        return tuple(
            n for n in self.notes if n.channel == channel and (pitch is None or n.note == pitch)
        )


@dataclass(frozen=True)
class TimedEvent:
    """One supported channel event inside a query interval.

    ``time_us`` is the exact time relative to the query start in
    microseconds as a :class:`fractions.Fraction`; ``time_us_float`` gives a
    floating-point view and ``time_seconds`` the same value in seconds.
    """

    index: int
    tick: int
    time_us: Fraction
    abs_time_us: Fraction
    kind: str
    channel: int
    note: Optional[int] = None
    velocity: Optional[int] = None
    program: Optional[int] = None
    controller: Optional[int] = None
    value: Optional[int] = None
    track: int = 0
    sequence: int = 0
    file_offset: int = 0

    @property
    def time_us_float(self) -> float:
        return float(self.time_us)

    @property
    def time_seconds(self) -> float:
        return float(self.time_us) / 1_000_000.0

    @property
    def time_seconds_exact(self) -> Fraction:
        return self.time_us / 1_000_000

    @property
    def type(self) -> str:
        """Alias for :attr:`kind`."""
        return self.kind

    @property
    def offset(self) -> int:
        """Alias for :attr:`file_offset`."""
        return self.file_offset

    @property
    def is_note_start(self) -> bool:
        return self.kind == "note_on" and (self.velocity or 0) > 0

    @property
    def is_note_end(self) -> bool:
        return self.kind == "note_off" or (
            self.kind == "note_on" and self.velocity == 0
        )

    @property
    def is_sustain_pedal(self) -> bool:
        return self.kind == "control_change" and self.controller == 64

    @property
    def pedal_down(self) -> bool:
        return self.is_sustain_pedal and (self.value or 0) >= SUSTAIN_THRESHOLD


@dataclass(frozen=True)
class QueryResult:
    """Result of :meth:`SMFScore.query`."""

    start_tick: int
    end_tick: int
    state: StateSnapshot
    events: Tuple[TimedEvent, ...]
    start_time_us: Fraction
    end_time_us: Fraction

    @property
    def notes(self) -> Tuple[SoundingNote, ...]:
        return self.state.notes

    @property
    def programs(self) -> Tuple[int, ...]:
        return self.state.programs

    @property
    def pedals(self) -> Tuple[bool, ...]:
        return self.state.pedals

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self):
        return iter(self.events)


# ---------------------------------------------------------------------------
# Tempo map (exact rational microsecond timing)
# ---------------------------------------------------------------------------


class TempoMap:
    """Piecewise tempo map built from the first track's tempo meta events.

    Times are :class:`fractions.Fraction` microseconds so that conversions
    never round or truncate sub-microsecond parts.  The implicit tempo of
    ``500000`` us/quarter is used before the first tempo event.  A tempo event
    at tick ``T`` (including one exactly at a query start) governs the
    segment beginning at ``T``.
    """

    def __init__(
        self,
        ticks_per_quarter: int,
        tempo_points: Sequence[Tuple[int, int]],
        default_tempo: int = DEFAULT_TEMPO_US_PER_QUARTER,
    ) -> None:
        self.ppq = int(ticks_per_quarter)
        self.default_tempo = int(default_tempo)

        seg_ticks: List[int] = [0]
        seg_tempos: List[int] = [self.default_tempo]
        seg_times: List[Fraction] = [Fraction(0)]

        cur_tick = 0
        cur_tempo = self.default_tempo
        cur_time = Fraction(0)

        for tick, tempo in tempo_points:
            tick = int(tick)
            tempo = int(tempo)
            at_tick = cur_time + Fraction(tick - cur_tick, self.ppq) * cur_tempo
            seg_ticks.append(tick)
            seg_tempos.append(tempo)
            seg_times.append(at_tick)
            cur_tick = tick
            cur_tempo = tempo
            cur_time = at_tick

        self._ticks = seg_ticks
        self._tempos = seg_tempos
        self._times = seg_times
        self.points: Tuple[Tuple[int, int], ...] = tuple(zip(seg_ticks, seg_tempos))

    def tick_to_us(self, tick: int) -> Fraction:
        """Absolute time in microseconds (exact) at ``tick``."""
        t = _as_tick(tick)
        i = bisect_right(self._ticks, t) - 1
        return self._times[i] + Fraction(t - self._ticks[i], self.ppq) * self._tempos[i]

    def tempo_at(self, tick: int) -> int:
        """Tempo (microseconds per quarter note) in effect at ``tick``."""
        t = _as_tick(tick)
        i = bisect_right(self._ticks, t) - 1
        return self._tempos[i]

    def __repr__(self) -> str:
        return "TempoMap(ppq=%d, points=%d)" % (self.ppq, len(self.points))


def _as_tick(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError("tick must be an integer, not bool")
    if isinstance(value, int):
        return value
    index = getattr(value, "__index__", None)
    if index is not None:
        return int(index())
    raise TypeError("tick must be an integer, got %r" % type(value).__name__)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class _Builder:
    """Flat compact column storage for all parsed channel events."""

    __slots__ = (
        "tick", "kind", "channel", "data_a", "data_b",
        "track", "sequence", "offset",
    )

    def __init__(self) -> None:
        self.tick = array("q")
        self.kind = array("B")
        self.channel = array("B")
        self.data_a = array("B")
        self.data_b = array("B")
        self.track = array("H")
        self.sequence = array("I")
        self.offset = array("Q")

    def add(
        self,
        tick: int,
        kind: int,
        channel: int,
        data_a: int,
        data_b: int,
        track: int,
        sequence: int,
        offset: int,
    ) -> None:
        self.tick.append(tick)
        self.kind.append(kind)
        self.channel.append(channel)
        self.data_a.append(data_a)
        self.data_b.append(data_b)
        self.track.append(track)
        self.sequence.append(sequence)
        self.offset.append(offset)


class _Parsed(NamedTuple):
    format: int
    ppq: int
    track_count: int
    builder: _Builder
    tempo_points: Tuple[Tuple[int, int], ...]
    track_end_ticks: Tuple[int, ...]
    track_names: Tuple[str, ...]
    unsupported: Tuple[UnsupportedReport, ...]


class _SMFParser:
    def __init__(self) -> None:
        self.tempo_points: List[Tuple[int, int]] = []
        self.unsupported: List[UnsupportedReport] = []

    # -- low level readers -------------------------------------------------

    def _fail(
        self,
        code: str,
        reason: str,
        offset: int,
        track: Optional[int] = None,
        detail: str = "",
    ) -> None:
        raise SMFParseError(ParseIssue(code, reason, offset, track, detail))

    def _vlq(
        self, data: bytes, pos: int, end: int, track: int
    ) -> Tuple[int, int]:
        """Read a variable-length quantity bounded by ``[pos, end)``.

        Raises :class:`SMFParseError` for truncation or encodings longer
        than four bytes.
        """
        value = 0
        start = pos
        for count in range(1, MAX_VLQ_BYTES + 2):  # read a 5th to detect overflow
            if pos >= end:
                self._fail(
                    "vlq_truncated",
                    "变长量（VLQ）在终止字节之前被截断，事件读过轨边界",
                    pos,
                    track,
                    "VLQ 起始于字节偏移 %d" % start,
                )
            byte = data[pos]
            byte_offset = pos
            pos += 1
            value = (value << 7) | (byte & 0x7F)
            if not (byte & 0x80):
                if count > MAX_VLQ_BYTES:
                    self._fail(
                        "vlq_too_long",
                        "变长量（VLQ）编码超过 %d 字节上限"
                        % MAX_VLQ_BYTES,
                        byte_offset,
                        track,
                        "VLQ 起始于字节偏移 %d" % start,
                    )
                return value, pos
        self._fail(
            "vlq_too_long",
            "变长量（VLQ）编码超过 %d 字节上限" % MAX_VLQ_BYTES,
            pos - 1,
            track,
            "VLQ 起始于字节偏移 %d" % start,
        )
        raise AssertionError("unreachable")  # pragma: no cover

    def _data_byte(
        self, data: bytes, pos: int, end: int, track: int, what: str
    ) -> Tuple[int, int]:
        if pos >= end:
            self._fail(
                "event_beyond_track",
                "事件数据（%s）读取越过了 MTrk 轨块声明的结束边界" % what,
                pos,
                track,
            )
        value = data[pos]
        if value & 0x80:
            self._fail(
                "invalid_data_byte",
                "MIDI 数据字节（%s）必须位于 0..127，不能带最高位" % what,
                pos,
                track,
                "字节值 0x%02x" % value,
            )
        return value, pos + 1

    # -- event classification ---------------------------------------------

    def _report_unsupported(
        self,
        code: str,
        reason: str,
        offset: int,
        track: int,
        channel: int,
        *,
        controller: Optional[int] = None,
        note: Optional[int] = None,
        value: Optional[int] = None,
    ) -> None:
        self.unsupported.append(
            UnsupportedReport(
                code=code,
                reason=reason,
                offset=offset,
                track=track,
                channel=channel,
                controller=controller,
                note=note,
                value=value,
            )
        )

    def _handle_channel(
        self,
        builder: _Builder,
        tick: int,
        status_offset: int,
        track: int,
        sequence: int,
        high_nibble: int,
        channel: int,
        data0: int,
        data1: Optional[int],
    ) -> None:
        if high_nibble == 0x9:  # note on
            builder.add(
                tick, NOTE_ON, channel, data0, data1 if data1 is not None else 0,
                track, sequence, status_offset,
            )
        elif high_nibble == 0x8:  # note off
            builder.add(
                tick, NOTE_OFF, channel, data0, data1 if data1 is not None else 0,
                track, sequence, status_offset,
            )
        elif high_nibble == 0xC:  # program change
            builder.add(tick, PROGRAM_CHANGE, channel, data0, 0,
                        track, sequence, status_offset)
        elif high_nibble == 0xB:  # control change
            if data0 == 64:
                builder.add(
                    tick, SUSTAIN_CC64, channel, 64,
                    data1 if data1 is not None else 0,
                    track, sequence, status_offset,
                )
            else:
                self._report_unsupported(
                    "unsupported_controller",
                    "控制变更 CC%d 会改变演奏，超出支持范围；本接口仅建模 "
                    "CC64 延音踏板" % data0,
                    status_offset, track, channel,
                    controller=data0, value=data1,
                )
        elif high_nibble == 0xA:  # polyphonic key pressure
            self._report_unsupported(
                "polyphonic_aftertouch",
                "复音触后（Polyphonic Aftertouch）会改变演奏，超出支持范围",
                status_offset, track, channel, note=data0, value=data1,
            )
        elif high_nibble == 0xD:  # channel pressure
            self._report_unsupported(
                "channel_aftertouch",
                "通道触后（Channel Aftertouch）会改变演奏，超出支持范围",
                status_offset, track, channel, value=data0,
            )
        elif high_nibble == 0xE:  # pitch bend
            value = data0 | ((data1 or 0) << 7)
            self._report_unsupported(
                "pitch_bend",
                "弯音轮（Pitch Bend）会改变演奏，超出支持范围",
                status_offset, track, channel, value=value,
            )
        else:  # pragma: no cover - guarded by caller
            self._fail(
                "invalid_status",
                "Unsupported channel status nibble 0x%X" % high_nibble,
                status_offset, track,
            )

    # -- one track ---------------------------------------------------------

    def parse_track(
        self, data: bytes, start: int, end: int, track: int, builder: _Builder
    ) -> Tuple[int, str]:
        """Parse one MTrk data region ``[start, end)``.

        Returns ``(final_tick, track_name)``.
        """
        pos = start
        tick = 0
        running_status = 0
        sequence = 0
        track_name = ""

        while pos < end:
            delta, pos = self._vlq(data, pos, end, track)
            tick += delta

            if pos >= end:
                self._fail(
                    "event_beyond_track",
                    "delta 时间之后缺少状态字节，事件读过轨边界",
                    pos,
                    track,
                )

            status_offset = pos
            status_byte = data[pos]

            if status_byte < 0x80:
                # Omitted status byte -> running status.  A track (or a
                # prefix of a track) without any preceding channel status has
                # no valid leading status.
                if running_status == 0:
                    self._fail(
                        "missing_running_status",
                        "省略状态字节（running status）事件没有有效的前导通道状态",
                        status_offset,
                        track,
                        "孤立数据字节 0x%02x" % status_byte,
                    )
                status = running_status
                data0 = status_byte
                pos += 1
                if (status >> 4) in (0xC, 0xD):
                    data1: Optional[int] = None
                else:
                    data1, pos = self._data_byte(
                        data, pos, end, track, "second data byte"
                    )
                self._handle_channel(
                    builder, tick, status_offset, track, sequence,
                    status >> 4, status & 0x0F, data0, data1,
                )
                sequence += 1
                continue

            # Explicit status byte.
            pos += 1

            if status_byte == 0xFF:  # meta event
                if pos >= end:
                    self._fail(
                        "event_beyond_track",
                        "元事件类型字节缺失，事件读过轨边界",
                        pos, track,
                    )
                meta_type = data[pos]
                pos += 1
                meta_len, pos = self._vlq(data, pos, end, track)
                meta_data_start = pos
                meta_data_end = pos + meta_len
                if meta_data_end > end:
                    self._fail(
                        "event_beyond_track",
                        "元事件数据读取越过 MTrk 轨块声明的结束边界",
                        end, track,
                        "元类型 0x%02x 声明 %d 字节，数据起始偏移 %d"
                        % (meta_type, meta_len, meta_data_start),
                    )
                if meta_type == 0x51:  # set tempo
                    if meta_len != 3:
                        self._fail(
                            "invalid_tempo_meta",
                            "速度元事件（0x51）必须恰好包含 3 个数据字节",
                            meta_data_start, track,
                            "实际长度 %d" % meta_len,
                        )
                    tempo = (
                        (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]
                    )
                    if tempo == 0:
                        self._fail(
                            "invalid_tempo_meta",
                            "速度值必须为非零的每四分音符微秒数",
                            meta_data_start, track,
                        )
                    if track == 0:
                        self.tempo_points.append((tick, tempo))
                elif meta_type == 0x03 and not track_name:  # track name
                    track_name = data[pos:meta_data_end].decode(
                        "utf-8", errors="replace"
                    )
                pos = meta_data_end
                continue

            if status_byte in (0xF0, 0xF7):  # SyEx / escape
                sysex_len, pos = self._vlq(data, pos, end, track)
                sysex_end = pos + sysex_len
                if sysex_end > end:
                    self._fail(
                        "event_beyond_track",
                        "系统独占（SysEx）事件数据读取越过 MTrk 轨块声明的结束边界",
                        end, track,
                        "事件 0x%02x 声明 %d 字节" % (status_byte, sysex_len),
                    )
                pos = sysex_end
                continue

            if status_byte < 0xF0:  # channel voice message 0x80..0xEF
                running_status = status_byte
                high_nibble = status_byte >> 4
                channel = status_byte & 0x0F
                if high_nibble in (0xC, 0xD):
                    data0, pos = self._data_byte(
                        data, pos, end, track, "data byte"
                    )
                    data1 = None
                else:
                    data0, pos = self._data_byte(
                        data, pos, end, track, "first data byte"
                    )
                    data1, pos = self._data_byte(
                        data, pos, end, track, "second data byte"
                    )
                self._handle_channel(
                    builder, tick, status_offset, track, sequence,
                    high_nibble, channel, data0, data1,
                )
                sequence += 1
                continue

            # 0xF1..0xFE (MTC, song position, real-time ...) are not valid
            # SMF channel/meta/SyEx events.
            self._fail(
                "invalid_status",
                "SMF 轨中出现无效或不支持的 MIDI 状态字节 0x%02x"
                % status_byte,
                status_offset,
                track,
            )

        return tick, track_name


def _read_source_bytes(source: Source) -> bytes:
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        with open(path, "rb") as handle:
            return handle.read()
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    read = getattr(source, "read", None)
    if callable(read):
        chunk = read()
        if isinstance(chunk, str):
            chunk = chunk.encode("latin-1")
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("file-like source .read() must return bytes")
        return bytes(chunk)
    raise TypeError(
        "source must be a file path, bytes, or a binary file-like object; "
        "got %r" % type(source).__name__
    )


def parse_smf_bytes(data: bytes) -> _Parsed:
    """Parse SMF bytes into compact columns (public-ish low level helper).

    Raises :class:`SMFParseError` for structural problems.  Valid but
    out-of-scope channel messages are returned in ``parsed.unsupported``.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("parse_smf_bytes expects bytes")
    data = bytes(data)
    size = len(data)

    if size < 8 or data[:4] != b"MThd":
        raise SMFParseError(
            ParseIssue(
                "not_midi",
                "文件不以 MThd 头部块开头，不是合法的 Standard MIDI File",
                0,
                None,
                "前 8 字节: %r" % data[:8],
            )
        )

    header_length = struct.unpack(">I", data[4:8])[0]
    if header_length < 6:
        raise SMFParseError(
            ParseIssue(
                "bad_header_length",
                "MThd 头部块声明长度小于 6 字节",
                4,
                None,
                "声明长度 %d" % header_length,
            )
        )

    header_end = 8 + header_length
    if header_end > size:
        raise SMFParseError(
            ParseIssue(
                "truncated_header",
                "MThd 头部块声明长度超出文件末尾",
                size,
                None,
                "头部长度 %d，文件大小 %d" % (header_length, size),
            )
        )

    fmt, declared_tracks, division = struct.unpack(">HHH", data[8:14])
    if fmt not in (0, 1):
        raise SMFParseError(
            ParseIssue(
                "unsupported_format",
                "仅支持 Standard MIDI File 格式 0 和格式 1",
                8,
                None,
                "头部声明格式 %d" % fmt,
            )
        )
    if division & 0x8000:
        raise SMFParseError(
            ParseIssue(
                "unsupported_timing",
                "仅支持以每四分音符 tick 数（PPQ）计时；不支持 SMPTE 计时",
                12,
                None,
                "division 字 0x%04x" % division,
            )
        )
    ppq = division & 0x7FFF
    if ppq == 0:
        raise SMFParseError(
            ParseIssue(
                "invalid_division",
                "每四分音符 tick 数（PPQ）必须非零",
                12,
                None,
                "division 字 0x%04x" % division,
            )
        )

    builder = _Builder()
    parser = _SMFParser()

    pos = header_end
    track_count = 0
    track_end_ticks: List[int] = []
    track_names: List[str] = []

    while pos + 8 <= size:
        chunk_id = bytes(data[pos:pos + 4])
        chunk_length = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        data_start = pos + 8
        data_end = data_start + chunk_length

        if chunk_id == b"MTrk":
            track_index = track_count
            if data_end > size:
                raise SMFParseError(
                    ParseIssue(
                        "truncated_track",
                        "第 %d 轨（MTrk）声明 %d 字节轨数据，但原文件在块数据"
                        "完整读取之前截断" % (track_index, chunk_length),
                        size,
                        track_index,
                        "块头位于字节偏移 %d；声明数据结束位置 %d；文件大小 %d"
                        % (pos, data_end, size),
                    )
                )
            end_tick, name = parser.parse_track(
                data, data_start, data_end, track_index, builder
            )
            track_end_ticks.append(end_tick)
            track_names.append(name)
            track_count += 1
            pos = data_end
        else:
            if data_end > size:
                raise SMFParseError(
                    ParseIssue(
                        "truncated_chunk",
                        "块 %r 声明 %d 字节数据，但超出文件末尾"
                        % (chunk_id, chunk_length),
                        size,
                        None,
                        "块头位于字节偏移 %d" % pos,
                    )
                )
            # Unknown chunk: skip its declared data.
            pos = data_end

    if pos < size:
        raise SMFParseError(
            ParseIssue(
                "trailing_bytes",
                "最后一个完整块头之后存在无法组成块头的尾随字节",
                pos,
                None,
                "剩余 %d 字节" % (size - pos),
            )
        )

    if track_count == 0:
        raise SMFParseError(
            ParseIssue(
                "no_tracks",
                "SMF 中未找到任何 MTrk 轨块",
                header_end,
                None,
                "MThd 声明轨数 %d" % declared_tracks,
            )
        )

    return _Parsed(
        format=fmt,
        ppq=ppq,
        track_count=track_count,
        builder=builder,
        tempo_points=tuple(parser.tempo_points),
        track_end_ticks=tuple(track_end_ticks),
        track_names=tuple(track_names),
        unsupported=tuple(parser.unsupported),
    )


# ---------------------------------------------------------------------------
# Runtime state + checkpoints
# ---------------------------------------------------------------------------


class _NoteRec(NamedTuple):
    press_id: int
    channel: int
    pitch: int
    velocity: int
    program: int
    held: bool
    tick: int
    track: int


class _Checkpoint(NamedTuple):
    index: int
    programs: Tuple[int, ...]
    pedals: Tuple[bool, ...]
    notes: Tuple[_NoteRec, ...]


class _RuntimeState:
    """Mutable performance state used by the checkpoint sweep and replays."""

    __slots__ = ("programs", "pedals", "notes")

    def __init__(self) -> None:
        self.programs: List[int] = [0] * 16
        self.pedals: List[bool] = [False] * 16
        self.notes: List[_NoteRec] = []

    @classmethod
    def from_checkpoint(cls, cp: _Checkpoint) -> "_RuntimeState":
        state = cls()
        state.programs = list(cp.programs)
        state.pedals = list(cp.pedals)
        state.notes = list(cp.notes)
        return state

    def apply(
        self,
        kind: int,
        channel: int,
        data_a: int,
        data_b: int,
        press_id: int,
        tick: int,
        track: int,
    ) -> None:
        if kind == NOTE_ON:
            if data_b == 0:
                # Zero-velocity note start is a note end.
                self._release_earliest_held(channel, data_a)
            else:
                self.notes.append(
                    _NoteRec(
                        press_id=press_id,
                        channel=channel,
                        pitch=data_a,
                        velocity=data_b,
                        program=self.programs[channel],
                        held=True,
                        tick=tick,
                        track=track,
                    )
                )
        elif kind == NOTE_OFF:
            self._release_earliest_held(channel, data_a)
        elif kind == PROGRAM_CHANGE:
            self.programs[channel] = data_a & 0x7F
        elif kind == SUSTAIN_CC64:
            pressed = data_b >= SUSTAIN_THRESHOLD
            was_pressed = self.pedals[channel]
            self.pedals[channel] = pressed
            if was_pressed and not pressed:
                # Pedal lifted: every key released while the pedal was down
                # stops sounding.  Keys still held are unaffected.
                self.notes = [
                    note
                    for note in self.notes
                    if not (note.channel == channel and not note.held)
                ]

    def _release_earliest_held(self, channel: int, pitch: int) -> None:
        for index, note in enumerate(self.notes):
            if note.channel == channel and note.pitch == pitch and note.held:
                if self.pedals[channel]:
                    # Pedal holds the note: mark the key as released but keep
                    # the instance sounding until the pedal lifts.
                    self.notes[index] = note._replace(held=False)
                else:
                    del self.notes[index]
                return
        # No matching pressed key: state stays unchanged (spec).


# ---------------------------------------------------------------------------
# The score
# ---------------------------------------------------------------------------


class SMFScore:
    """A loaded Standard MIDI File with repeatable range queries.

    Use :meth:`load` to construct; instances are effectively immutable from
    the caller's perspective and safe to query repeatedly (and from multiple
    threads for separate queries, though the stated scenario is single
    process).
    """

    def __init__(
        self,
        *,
        fmt: int,
        ppq: int,
        track_count: int,
        total_ticks: int,
        track_names: Sequence[str],
        tempo_map: TempoMap,
        ticks: array,
        kinds: array,
        channels: array,
        data_a: array,
        data_b: array,
        tracks: array,
        sequences: array,
        offsets: array,
        press_ids: array,
        checkpoints: Sequence[_Checkpoint],
        checkpoint_every: int,
        unsupported: Sequence[UnsupportedReport],
        source_name: Optional[str] = None,
    ) -> None:
        self._format = fmt
        self._ppq = ppq
        self._track_count = track_count
        self._total_ticks = total_ticks
        self._track_names = tuple(track_names)
        self._tempo = tempo_map
        self._ticks = ticks
        self._kinds = kinds
        self._channels = channels
        self._data_a = data_a
        self._data_b = data_b
        self._tracks = tracks
        self._sequences = sequences
        self._offsets = offsets
        self._press_ids = press_ids
        self._checkpoints = tuple(checkpoints)
        self._checkpoint_every = checkpoint_every
        self._unsupported = tuple(unsupported)
        self._source_name = source_name

    # -- construction -----------------------------------------------------

    @classmethod
    def load(
        cls,
        source: Source,
        *,
        on_unsupported: str = "raise",
        checkpoint_every: int = _CHECKPOINT_EVERY,
    ) -> "SMFScore":
        """Load an SMF from a path, ``bytes`` or a binary file-like object.

        Args:
            source: file path (``str``/``os.PathLike``), raw bytes, or a
                binary file object with ``.read()``.
            on_unsupported: ``"raise"`` (default) raises
                :class:`SMFUnsupportedChannelMessage` listing every
                out-of-scope channel message with its byte position;
                ``"skip"`` (alias ``"collect"``/``"ignore"``) loads the
                score and exposes the reports via :attr:`unsupported`,
                excluding those messages from query results.
            checkpoint_every: event-index interval for state checkpoints.
                Smaller values make individual queries replay fewer events
                at the cost of more checkpoints.

        Raises:
            SMFParseError: the file is not a supported/structurally valid SMF.
            SMFUnsupportedChannelMessage: unsupported performance messages
                were found and ``on_unsupported="raise"``.
            TypeError: ``source`` has an unsupported type.
        """
        if not isinstance(checkpoint_every, int) or isinstance(
            checkpoint_every, bool
        ) or checkpoint_every < 1:
            raise ValueError("checkpoint_every must be a positive integer")
        if on_unsupported not in ("raise", "skip", "collect", "ignore"):
            raise ValueError(
                "on_unsupported must be 'raise' or 'skip', got %r"
                % on_unsupported
            )

        source_name = None
        if isinstance(source, (str, os.PathLike)):
            source_name = os.fspath(source)
        elif hasattr(source, "name") and isinstance(getattr(source, "name"), str):
            source_name = source.name

        data = _read_source_bytes(source)
        parsed = parse_smf_bytes(data)

        if parsed.unsupported and on_unsupported == "raise":
            raise SMFUnsupportedChannelMessage(parsed.unsupported)

        builder = parsed.builder
        event_count = len(builder.tick)

        # Stable global ordering: concatenate tracks in file order (each
        # already in within-track order) and stable-sort by tick.  Equal
        # ticks therefore keep (track order, within-track order).
        order = sorted(range(event_count), key=builder.tick.__getitem__)

        g_tick = array("q")
        g_kind = array("B")
        g_channel = array("B")
        g_a = array("B")
        g_b = array("B")
        g_track = array("H")
        g_seq = array("I")
        g_offset = array("Q")
        g_press = array("q")

        next_press_id = 0
        for global_index in order:
            g_tick.append(builder.tick[global_index])
            kind = builder.kind[global_index]
            g_kind.append(kind)
            g_channel.append(builder.channel[global_index])
            g_a.append(builder.data_a[global_index])
            g_b.append(builder.data_b[global_index])
            g_track.append(builder.track[global_index])
            g_seq.append(builder.sequence[global_index])
            g_offset.append(builder.offset[global_index])
            if kind == NOTE_ON and builder.data_b[global_index] > 0:
                next_press_id += 1
                g_press.append(next_press_id)
            else:
                g_press.append(0)

        del order, builder

        tempo_map = TempoMap(parsed.ppq, parsed.tempo_points)
        total_ticks = max(parsed.track_end_ticks, default=0)

        # Build periodic full-state checkpoints in global event order.
        checkpoints: List[_Checkpoint] = [
            _Checkpoint(0, (0,) * 16, (False,) * 16, ())
        ]
        state = _RuntimeState()
        interval = checkpoint_every
        for i in range(event_count):
            state.apply(
                g_kind[i], g_channel[i], g_a[i], g_b[i],
                g_press[i], g_tick[i], g_track[i],
            )
            if (i + 1) % interval == 0:
                checkpoints.append(
                    _Checkpoint(
                        i + 1,
                        tuple(state.programs),
                        tuple(state.pedals),
                        tuple(state.notes),
                    )
                )

        return cls(
            fmt=parsed.format,
            ppq=parsed.ppq,
            track_count=parsed.track_count,
            total_ticks=total_ticks,
            track_names=parsed.track_names,
            tempo_map=tempo_map,
            ticks=g_tick,
            kinds=g_kind,
            channels=g_channel,
            data_a=g_a,
            data_b=g_b,
            tracks=g_track,
            sequences=g_seq,
            offsets=g_offset,
            press_ids=g_press,
            checkpoints=checkpoints,
            checkpoint_every=interval,
            unsupported=parsed.unsupported if on_unsupported != "raise" else (),
            source_name=source_name,
        )

    # -- metadata ----------------------------------------------------------

    @property
    def format(self) -> int:
        """SMF format (0 or 1)."""
        return self._format

    @property
    def ticks_per_quarter(self) -> int:
        """PPQ: ticks per quarter note."""
        return self._ppq

    ppq = ticks_per_quarter
    division = ticks_per_quarter

    @property
    def track_count(self) -> int:
        """Number of MTrk chunks in file order."""
        return self._track_count

    @property
    def track_names(self) -> Tuple[str, ...]:
        return self._track_names

    @property
    def event_count(self) -> int:
        """Number of retained (supported) channel events in global order."""
        return len(self._ticks)

    @property
    def total_ticks(self) -> int:
        """End tick of the longest track (its final delta/EOT tick)."""
        return self._total_ticks

    @property
    def tempo_map(self) -> TempoMap:
        return self._tempo

    @property
    def unsupported(self) -> Tuple[UnsupportedReport, ...]:
        """Out-of-scope messages retained when loaded with ``on_unsupported=
        "skip"``; empty under the default raise policy (load would have
        failed)."""
        return self._unsupported

    @property
    def source_name(self) -> Optional[str]:
        return self._source_name

    def tick_to_us(self, tick: int) -> Fraction:
        """Exact absolute time in microseconds at ``tick``."""
        return self._tempo.tick_to_us(tick)

    @property
    def duration_us(self) -> Fraction:
        """Exact duration of the score in microseconds."""
        return self._tempo.tick_to_us(self._total_ticks)

    @property
    def length_seconds(self) -> float:
        """Duration in seconds (float view of :attr:`duration_us`)."""
        return float(self.duration_us) / 1_000_000.0

    # -- query -------------------------------------------------------------

    def snapshot_at(self, tick: int) -> StateSnapshot:
        """Return the state immediately before the events at ``tick``."""
        return self.query(tick, tick).state

    def events_between(self, start_tick: int, end_tick: int) -> Tuple[TimedEvent, ...]:
        """Return only the ordered events of ``[start_tick, end_tick)``."""
        return self.query(start_tick, end_tick).events

    def query(self, start_tick: int, end_tick: int) -> QueryResult:
        """Query the interval ``[start_tick, end_tick)``.

        The returned snapshot is the state *before* any event at
        ``start_tick``; events exactly at the start are included in
        :attr:`QueryResult.events` with relative time zero (or the exact
        mapped time when multiple tempo segments... they are zero by
        construction).

        Queries are independent and may jump forwards or backwards; no
        internal cursor is advanced.
        """
        start = _as_tick(start_tick)
        end = _as_tick(end_tick)
        if start < 0:
            raise ValueError("start_tick must be >= 0, got %d" % start)
        if end < start:
            raise ValueError(
                "end_tick (%d) must be >= start_tick (%d)" % (end, start)
            )

        ticks = self._ticks
        lo = bisect_left(ticks, start)  # events with tick < start
        hi = bisect_left(ticks, end)    # events with tick < end

        # Reconstruct the pre-start state from the nearest checkpoint.
        interval = self._checkpoint_every
        checkpoint = self._checkpoints[lo // interval]
        state = _RuntimeState.from_checkpoint(checkpoint)
        for i in range(checkpoint.index, lo):
            state.apply(
                self._kinds[i],
                self._channels[i],
                self._data_a[i],
                self._data_b[i],
                self._press_ids[i],
                self._ticks[i],
                self._tracks[i],
            )

        start_us = self._tempo.tick_to_us(start)

        notes = tuple(
            SoundingNote(
                press_id=note.press_id,
                channel=note.channel,
                note=note.pitch,
                velocity=note.velocity,
                program=note.program,
                held=note.held,
                start_tick=note.tick,
                track=note.track,
            )
            for note in state.notes
        )
        snapshot = StateSnapshot(
            programs=tuple(state.programs),
            pedals=tuple(state.pedals),
            notes=notes,
        )

        events: List[TimedEvent] = []
        for i in range(lo, hi):
            kind_code = self._kinds[i]
            tick = ticks[i]
            abs_us = self._tempo.tick_to_us(tick)
            if kind_code == NOTE_ON:
                note: Optional[int] = self._data_a[i]
                velocity: Optional[int] = self._data_b[i]
                program = None
                controller = None
                value = None
            elif kind_code == NOTE_OFF:
                note = self._data_a[i]
                velocity = self._data_b[i]
                program = None
                controller = None
                value = None
            elif kind_code == PROGRAM_CHANGE:
                note = None
                velocity = None
                program = self._data_a[i]
                controller = None
                value = None
            else:  # SUSTAIN_CC64
                note = None
                velocity = None
                program = None
                controller = self._data_a[i]
                value = self._data_b[i]

            events.append(
                TimedEvent(
                    index=i,
                    tick=tick,
                    time_us=abs_us - start_us,
                    abs_time_us=abs_us,
                    kind=_KIND_NAMES[kind_code],
                    channel=self._channels[i],
                    note=note,
                    velocity=velocity,
                    program=program,
                    controller=controller,
                    value=value,
                    track=self._tracks[i],
                    sequence=self._sequences[i],
                    file_offset=self._offsets[i],
                )
            )

        return QueryResult(
            start_tick=start,
            end_tick=end,
            state=snapshot,
            events=tuple(events),
            start_time_us=start_us,
            end_time_us=self._tempo.tick_to_us(end),
        )

    # Descriptive aliases for the range query.
    query_range = query
    seek = query

    def __repr__(self) -> str:
        return (
            "SMFScore(format=%d, ppq=%d, tracks=%d, events=%d, total_ticks=%d)"
            % (
                self._format,
                self._ppq,
                self._track_count,
                len(self._ticks),
                self._total_ticks,
            )
        )


# ---------------------------------------------------------------------------
# Module-level convenience functions and friendly aliases
# ---------------------------------------------------------------------------


def load_score(
    source: Source,
    *,
    on_unsupported: str = "raise",
    checkpoint_every: int = _CHECKPOINT_EVERY,
) -> SMFScore:
    """Load an :class:`SMFScore` (see :meth:`SMFScore.load`)."""
    return SMFScore.load(
        source,
        on_unsupported=on_unsupported,
        checkpoint_every=checkpoint_every,
    )


def open_score(
    source: Source,
    *,
    on_unsupported: str = "raise",
    checkpoint_every: int = _CHECKPOINT_EVERY,
) -> SMFScore:
    """Alias for :func:`load_score`."""
    return load_score(
        source,
        on_unsupported=on_unsupported,
        checkpoint_every=checkpoint_every,
    )


def load(
    source: Source,
    *,
    on_unsupported: str = "raise",
    checkpoint_every: int = _CHECKPOINT_EVERY,
) -> SMFScore:
    """Alias for :func:`load_score`."""
    return load_score(
        source,
        on_unsupported=on_unsupported,
        checkpoint_every=checkpoint_every,
    )


# Names that callers might reasonably expect for the main class.
SMFQuery = SMFScore
SMF = SMFScore
MidiScore = SMFScore
MIDIScore = SMFScore
SMFSeeker = SMFScore
MidiQuery = SMFScore
Score = SMFScore
MIDIQuery = SMFScore


def query_file(
    source: Source,
    start_tick: int,
    end_tick: int,
    *,
    on_unsupported: str = "raise",
    checkpoint_every: int = _CHECKPOINT_EVERY,
) -> QueryResult:
    """Load ``source`` and return ``score.query(start_tick, end_tick)``.

    Convenience for one-shot queries; for repeated queries load once with
    :meth:`SMFScore.load` and call :meth:`SMFScore.query` repeatedly.
    """
    return SMFScore.load(
        source,
        on_unsupported=on_unsupported,
        checkpoint_every=checkpoint_every,
    ).query(start_tick, end_tick)


# ---------------------------------------------------------------------------
# Optional command line interface: python -m mutagen.smf_query ...
# ---------------------------------------------------------------------------


def _fraction_to_json(value: Fraction) -> Any:
    return {"numerator": value.numerator, "denominator": value.denominator,
            "float": float(value)}


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mutagen.smf_query",
        description="Query a Standard MIDI File's state and event ranges.",
    )
    parser.add_argument("file", help="path to a .mid/.midi file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="print metadata and duration")
    p_info.add_argument("--lenient", action="store_true",
                        help="ignore out-of-scope channel messages")

    p_query = sub.add_parser("query", help="query [START, END) in ticks")
    p_query.add_argument("start", type=int)
    p_query.add_argument("end", type=int)
    p_query.add_argument("--lenient", action="store_true")

    args = parser.parse_args(argv)
    policy = "skip" if getattr(args, "lenient", False) else "raise"
    score = SMFScore.load(args.file, on_unsupported=policy)

    if args.command == "info":
        import json
        print(json.dumps({
            "file": score.source_name,
            "format": score.format,
            "ppq": score.ticks_per_quarter,
            "tracks": score.track_count,
            "events": score.event_count,
            "total_ticks": score.total_ticks,
            "duration_us": _fraction_to_json(score.duration_us),
            "length_seconds": score.length_seconds,
            "tempo_points": [
                {"tick": t, "tempo_us_per_quarter": q}
                for t, q in score.tempo_map.points
            ],
            "track_names": list(score.track_names),
        }, indent=2))
        return 0

    result = score.query(args.start, args.end)
    import json
    payload = {
        "start_tick": result.start_tick,
        "end_tick": result.end_tick,
        "start_time_us": _fraction_to_json(result.start_time_us),
        "end_time_us": _fraction_to_json(result.end_time_us),
        "state": {
            "programs": list(result.state.programs),
            "pedals": list(result.state.pedals),
            "notes": [
                {
                    "press_id": n.press_id,
                    "channel": n.channel,
                    "note": n.note,
                    "velocity": n.velocity,
                    "program": n.program,
                    "held": n.held,
                    "start_tick": n.start_tick,
                    "track": n.track,
                }
                for n in result.state.notes
            ],
        },
        "events": [
            {
                "index": e.index,
                "tick": e.tick,
                "time_us": _fraction_to_json(e.time_us),
                "kind": e.kind,
                "channel": e.channel,
                "note": e.note,
                "velocity": e.velocity,
                "program": e.program,
                "controller": e.controller,
                "value": e.value,
                "track": e.track,
                "sequence": e.sequence,
                "file_offset": e.file_offset,
            }
            for e in result.events
        ],
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())

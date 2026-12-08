# Copyright (C) 2026
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

"""Streaming, multi-track Ogg Opus ingestion and verification.

A single Ogg multiplex group may contain several logical Opus streams
(e.g. a live front-of-house recording and a monitor/return feed).  The
stock :class:`mutagen.oggopus.OggOpus` reader only inspects the first
Opus stream it encounters.  This module provides a chunk-feeding
receiver that:

* parses Ogg pages incrementally (chunk boundaries are irrelevant);
* verifies capture patterns, page completeness and CRCs;
* reassembles packets that span pages and validates Opus encapsulation
  (RFC 6716 frame packing) and Ogg Opus timing (RFC 7845) at 48 kHz;
* isolates per-track failures so that every other legal track is still
  delivered;
* delivers each verified track as a byte-for-byte extract of its own
  pages, i.e. a standalone, standard Ogg Opus file keyed by the
  original logical stream serial number.

Tracks are delivered as soon as their end-of-stream page has been
received and verified -- it is not necessary to wait for other tracks
or for the upload to finish.  Once delivered a track is immutable and
later corruption of the same recording can not withdraw it.

Typical usage::

    receiver = OggOpusMultiTrackReceiver()
    for chunk in read_chunks():
        receiver.feed(chunk)
    receiver.finish()

    for serial, track in receiver.tracks.items():
        track.write("track-%d.opus" % serial)
        print(serial, track.channels, track.duration, track.tags)

The receiver collects structured :class:`OggOpusTrackError` reports for
individual bad tracks and stores a recording-wide
:class:`OggPageIngestError` in :attr:`fatal_error` for bad capture
markers, truncated pages and CRC failures.  Pass
``raise_on_error=True`` to make :meth:`feed`/:meth:`finish` raise the
recording-wide error instead (the already delivered tracks remain
available on the receiver).  Call :meth:`reset` (or create a new
receiver) to process the next recording in the same process.
"""

import struct
from io import BytesIO
from typing import Callable, Dict, List, Optional, Tuple

from mutagen.ogg import error as OggError

__all__ = [
    "MultiTrackOggOpusError",
    "OggOpusMultiTrackError",
    "OggPageIngestError",
    "OggCapturePatternError",
    "OggPageTruncatedError",
    "OggPageCrcError",
    "OggPageVersionError",
    "OggOpusTrackError",
    "OggOpusPacketError",
    "OpusPacketInfo",
    "parse_opus_packet",
    "OggOpusTrack",
    "OggOpusMultiTrackReceiver",
    "MultiTrackOggOpusReceiver",
    "OggOpusReceiver",
    "OggOpusMultiTrack",
    "MultiTrackOggOpus",
    "OggOpusMultiTrackReader",
    "MultiTrackOggOpusReader",
    "OggOpusMultiTrackSplitter",
    "OggOpusSplitter",
    "OggOpusStreamReceiver",
    "OggOpusMuxReceiver",
    "OggOpusMuxReader",
    "MultiTrackOpusReceiver",
    "OggMultiTrackOpusReceiver",
    "OggOpusTrackReader",
    "OggOpusIngestReceiver",
    "OggOpusSplitResult",
    "split_ogg_opus",
    "split_multi_track_oggopus",
    "read_multi_track_oggopus",
    "split_ogg_opus_file",
    "ogg_crc32",
    "main",
]


OGGS_CAPTURE = b"OggS"
PAGE_HEADER_SIZE = 27
OGG_CRC_POLY = 0x04C11DB7
OPUS_SAMPLE_RATE = 48000
SAMPLES_PER_MS = OPUS_SAMPLE_RATE // 1000  # 48 samples per millisecond
OPUS_HEAD_MAGIC = b"OpusHead"
OPUS_TAGS_MAGIC = b"OpusTags"
MAX_OPUS_FRAME_BYTES = 1275
# RFC 6716: the audio duration inside one Opus packet MUST NOT exceed
# 120 ms, i.e. 5760 samples at 48 kHz.
MAX_OPUS_PACKET_SAMPLES = 120 * SAMPLES_PER_MS  # 5760

# RFC 6716 Table 2: frame duration in 48 kHz PCM samples for TOC
# configuration numbers 0..31.  Every configuration is defined.
_CONFIG_FRAME_SAMPLES = (
    480, 960, 1920, 2880,    # 0..3   SILK-only NB  10/20/40/60 ms
    480, 960, 1920, 2880,    # 4..7   SILK-only MB  10/20/40/60 ms
    480, 960, 1920, 2880,    # 8..11  SILK-only WB  10/20/40/60 ms
    480, 960,                # 12..13 Hybrid SWB   10/20 ms
    480, 960,                # 14..15 Hybrid FB    10/20 ms
    120, 240, 480, 960,      # 16..19 CELT-only NB  2.5/5/10/20 ms
    120, 240, 480, 960,      # 20..23 CELT-only WB  2.5/5/10/20 ms
    120, 240, 480, 960,      # 24..27 CELT-only SWB 2.5/5/10/20 ms
    120, 240, 480, 960,      # 28..31 CELT-only FB  2.5/5/10/20 ms
)
assert len(_CONFIG_FRAME_SAMPLES) == 32


def _build_ogg_crc_table() -> Tuple[int, ...]:
    table = []
    for i in range(256):
        crc = i << 24
        for _ in range(8):
            if crc & 0x80000000:
                crc = ((crc << 1) ^ OGG_CRC_POLY) & 0xFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFF
        table.append(crc)
    return tuple(table)


_OGG_CRC_TABLE = _build_ogg_crc_table()


def ogg_crc32(data: bytes) -> int:
    """Return the Ogg CRC-32 (MSB-first, polynomial 0x04c11db7).

    The CRC field of an Ogg page must be zeroed while computing the
    checksum over the rest of the page.
    """

    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _OGG_CRC_TABLE[
            ((crc >> 24) ^ byte) & 0xFF]
    return crc & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class MultiTrackOggOpusError(OggError):
    """Base class for multi-track Ogg Opus ingestion errors.

    Attributes:
        offset: 0-based byte position in the original input where the
            problem was detected (``None`` if not applicable).
        position: Alias for ``offset``.
        serial: Logical stream serial number involved (``None`` for
            recording-wide page errors).
        reason: Stable machine-readable reason code.
    """

    reason = "multi_track_ogg_opus_error"

    def __init__(self, message: str = "", *,
                 offset: Optional[int] = None,
                 serial: Optional[int] = None,
                 reason: Optional[str] = None):
        super().__init__(message)
        self.offset = offset
        self.position = offset
        self.serial = serial
        if reason is not None:
            self.reason = reason

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.offset is not None:
            parts.append("at input offset %d" % self.offset)
        if self.serial is not None:
            parts.append("serial %d" % self.serial)
        if self.reason:
            parts.append("reason=%s" % self.reason)
        return " (" + "; ".join(parts[1:]) + ")" if len(parts) > 1 else parts[0]


# Mutagen's module-import convention (tests/test___init__.py) expects an
# ``error`` subclass of mutagen.MutagenError on every format module.
error = MultiTrackOggOpusError
OggOpusMultiTrackError = MultiTrackOggOpusError


class OggPageIngestError(MultiTrackOggOpusError):
    """An Ogg page-level failure that stops verification of the recording.

    Bad capture markers, truncated page bodies and CRC/checksum
    failures are reported as this type (or a subclass).  Tracks that
    were already fully verified and delivered remain available; tracks
    that were not finished are not delivered.
    """

    reason = "ogg_page_error"


class OggCapturePatternError(OggPageIngestError):
    """The ``OggS`` capture pattern was expected at a page boundary."""

    reason = "bad_capture_pattern"


class OggPageTruncatedError(OggPageIngestError):
    """A page header or body is incomplete at end of input."""

    reason = "page_truncated"


class OggPageCrcError(OggPageIngestError):
    """A complete page failed its Ogg CRC checksum."""

    reason = "crc_mismatch"


class OggPageVersionError(OggPageIngestError):
    """The Ogg stream structure version is not supported."""

    reason = "unsupported_ogg_version"


class OggOpusTrackError(MultiTrackOggOpusError):
    """A complete, checksum-valid page broke one logical track's rules.

    The owning track is rejected; every other logical track keeps being
    verified and may still be delivered.
    """

    reason = "track_verification_error"


class OggOpusPacketError(OggOpusTrackError):
    """An Opus packet failed encapsulation/frame-length validation."""

    reason = "opus_packet_framing"


# ---------------------------------------------------------------------------
# Opus packet encapsulation validation (RFC 6716 section 3.2)
# ---------------------------------------------------------------------------


class _OpusFramingError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


class OpusPacketInfo(object):
    """Parsed encapsulation information for one Opus packet.

    Attributes:
        toc (int): Raw TOC byte.
        config (int): TOC configuration number (0..31).
        stereo (int): TOC stereo flag (0 mono, 1 stereo).
        code (int): TOC frame-code (0..3).
        frame_count (int): Number of Opus frames in the packet.
        frame_duration_samples (int): Duration of one frame at 48 kHz.
        duration_samples (int): Total packet duration at 48 kHz.
        frame_lengths (tuple[int]): Compressed length of every frame.
        vbr (bool): Whether code 3 uses variable frame lengths.
        padding_bytes (int): Opus-layer padding bytes (code 3 only).
    """

    __slots__ = ("toc", "config", "stereo", "code", "frame_count",
                 "frame_duration_samples", "duration_samples",
                 "frame_lengths", "vbr", "padding_bytes")

    def __init__(self, toc: int, config: int, stereo: int, code: int,
                 frame_count: int, frame_duration_samples: int,
                 frame_lengths: List[int], vbr: bool, padding_bytes: int):
        self.toc = toc
        self.config = config
        self.stereo = stereo
        self.code = code
        self.frame_count = frame_count
        self.frame_duration_samples = frame_duration_samples
        self.duration_samples = frame_count * frame_duration_samples
        self.frame_lengths = tuple(frame_lengths)
        self.vbr = vbr
        self.padding_bytes = padding_bytes

    def __repr__(self) -> str:
        return ("<OpusPacketInfo config=%d stereo=%d code=%d frames=%d "
                "duration=%d samples lengths=%r>" % (
                    self.config, self.stereo, self.code, self.frame_count,
                    self.duration_samples, self.frame_lengths))


def _read_opus_length(packet: bytes, pos: int) -> Tuple[int, int]:
    """Read one Opus frame length encoding (RFC 6716 3.2.1).

    Returns ``(length, bytes_consumed)``.
    """

    first = packet[pos]
    if first < 252:
        return first, 1
    if pos + 1 >= len(packet):
        raise _OpusFramingError(
            "frame_length_truncated",
            "frame length marker %d at packet byte %d needs a second byte"
            % (first, pos))
    second = packet[pos + 1]
    return second * 4 + first, 2


def parse_opus_packet(packet: bytes) -> OpusPacketInfo:
    """Validate the encapsulation of one raw Opus packet.

    This only checks packet framing, internal frame lengths and the
    timing implied by the TOC configuration.  It does not decode or
    judge the compressed audio payload.

    Raises:
        OggOpusPacketError is not raised here; :class:`_OpusFramingError`
        with a stable ``reason`` is raised for malformed packets.
    """

    if not isinstance(packet, (bytes, bytearray)) or len(packet) == 0:
        raise _OpusFramingError("empty_packet", "Opus packet is empty")

    data = bytes(packet)
    size = len(data)
    toc = data[0]
    config = toc >> 3
    stereo = (toc >> 2) & 0x01
    code = toc & 0x03
    frame_duration = _CONFIG_FRAME_SAMPLES[config]

    frame_lengths: List[int] = []
    frame_count = 0
    vbr = False
    padding_bytes = 0
    pos = 1

    if code == 0:
        # One frame; its length is the whole remaining payload.
        frame_count = 1
        length = size - 1
        if length > MAX_OPUS_FRAME_BYTES:
            raise _OpusFramingError(
                "frame_length_out_of_range",
                "single frame is %d bytes, maximum is %d"
                % (length, MAX_OPUS_FRAME_BYTES))
        frame_lengths = [length]

    elif code == 1:
        # Two equally sized frames; the payload after TOC must be even.
        payload = size - 1
        if payload % 2 != 0:
            raise _OpusFramingError(
                "code1_odd_payload",
                "code 1 packet has %d payload bytes after TOC, "
                "which is not even" % payload)
        length = payload // 2
        if length > MAX_OPUS_FRAME_BYTES:
            raise _OpusFramingError(
                "frame_length_out_of_range",
                "each code 1 frame is %d bytes, maximum is %d"
                % (length, MAX_OPUS_FRAME_BYTES))
        frame_count = 2
        frame_lengths = [length, length]

    elif code == 2:
        # Two frames with an explicitly encoded length for the first.
        first_length, header_len = _read_opus_length(data, 1)
        pos = 1 + header_len
        remaining = size - pos
        if first_length > remaining:
            raise _OpusFramingError(
                "frame_length_out_of_range",
                "first code 2 frame declares %d bytes but only %d payload "
                "bytes remain after its length field"
                % (first_length, remaining))
        second_length = remaining - first_length
        if first_length > MAX_OPUS_FRAME_BYTES or \
                second_length > MAX_OPUS_FRAME_BYTES:
            raise _OpusFramingError(
                "frame_length_out_of_range",
                "code 2 frame length exceeds %d bytes"
                % MAX_OPUS_FRAME_BYTES)
        frame_count = 2
        frame_lengths = [first_length, second_length]

    else:  # code == 3
        if size < 2:
            raise _OpusFramingError(
                "code3_short_packet",
                "code 3 packet must contain at least the TOC and count byte")
        count_byte = data[1]
        # Wire bit order (RFC 6716 Figure 5): |v|p|     M     |, where the
        # leftmost column is the most significant integer bit.
        vbr = bool((count_byte >> 7) & 0x01)
        has_padding = bool((count_byte >> 6) & 0x01)
        frame_count = count_byte & 0x3F
        if frame_count == 0:
            raise _OpusFramingError(
                "frame_count_zero",
                "code 3 packet signals zero frames")
        pos = 2

        padding_header_len = 0
        if has_padding:
            pad_marker = data[pos]
            pos += 1
            if pad_marker == 255:
                if pos >= size:
                    raise _OpusFramingError(
                        "padding_length_truncated",
                        "Opus padding length marker 255 needs another byte")
                padding_bytes = 254 + data[pos]
                pos += 1
                padding_header_len = 2
            else:
                padding_bytes = pad_marker
                padding_header_len = 1
            padding_total = padding_header_len + padding_bytes
            if padding_total > size - 2:
                raise _OpusFramingError(
                    "padding_too_large",
                    "Opus padding (%d bytes including its length encoding) "
                    "exceeds packet payload" % padding_total)

        if frame_count * frame_duration > MAX_OPUS_PACKET_SAMPLES:
            raise _OpusFramingError(
                "packet_duration_too_long",
                "packet with %d frames of %d samples lasts %d samples "
                "(%.1f ms), exceeding the 120 ms Opus limit" % (
                    frame_count, frame_duration,
                    frame_count * frame_duration,
                    frame_count * frame_duration / 48.0))

        if not vbr:
            # Constant bitrate: all M frames share R/M bytes.
            remaining = size - 2 - padding_header_len - padding_bytes
            if remaining < 0 or remaining % frame_count != 0:
                raise _OpusFramingError(
                    "code3_cbr_size_mismatch",
                    "CBR code 3 packet has %d frame bytes for %d frames, "
                    "which is not an integer number of bytes per frame"
                    % (remaining, frame_count))
            length = remaining // frame_count
            if length > MAX_OPUS_FRAME_BYTES:
                raise _OpusFramingError(
                    "frame_length_out_of_range",
                    "each CBR code 3 frame is %d bytes, maximum is %d"
                    % (length, MAX_OPUS_FRAME_BYTES))
            frame_lengths = [length] * frame_count
        else:
            # Variable bitrate: M-1 lengths are signalled; the last frame
            # consumes whatever data remains before the trailing padding.
            declared: List[int] = []
            for _ in range(frame_count - 1):
                length, header_len = _read_opus_length(data, pos)
                pos += header_len
                declared.append(length)
            frame_region_end = size - padding_bytes
            if pos > frame_region_end:
                raise _OpusFramingError(
                    "frame_length_out_of_range",
                    "code 3 length fields run past the frame data region")
            frame_bytes_total = frame_region_end - pos
            declared_sum = sum(declared)
            if declared_sum > frame_bytes_total:
                raise _OpusFramingError(
                    "frame_length_out_of_range",
                    "sum of signalled frame lengths (%d) exceeds available "
                    "frame bytes (%d)" % (declared_sum, frame_bytes_total))
            last_length = frame_bytes_total - declared_sum
            if any(length > MAX_OPUS_FRAME_BYTES for length in declared) \
                    or last_length > MAX_OPUS_FRAME_BYTES:
                raise _OpusFramingError(
                    "frame_length_out_of_range",
                    "an Opus frame exceeds the %d byte maximum"
                    % MAX_OPUS_FRAME_BYTES)
            frame_lengths = declared + [last_length]

    return OpusPacketInfo(
        toc=toc, config=config, stereo=stereo, code=code,
        frame_count=frame_count,
        frame_duration_samples=frame_duration,
        frame_lengths=frame_lengths, vbr=vbr,
        padding_bytes=padding_bytes)


# ---------------------------------------------------------------------------
# Parsed Ogg page
# ---------------------------------------------------------------------------


class _PageGroup(object):
    """One lacing group: a packet chunk and whether the packet closed."""

    __slots__ = ("chunk", "closed")

    def __init__(self, chunk: bytes, closed: bool):
        self.chunk = chunk
        self.closed = closed


class _ParsedPage(object):
    __slots__ = ("raw", "offset", "version", "flags", "granule", "serial",
                 "sequence", "crc_stored", "segment_count", "groups", "size")

    def __init__(self, raw: bytes, offset: int, version: int, flags: int,
                 granule: int, serial: int, sequence: int, crc_stored: int,
                 segment_count: int, groups: List[_PageGroup], size: int):
        self.raw = raw
        self.offset = offset
        self.version = version
        self.flags = flags
        self.granule = granule
        self.serial = serial
        self.sequence = sequence
        self.crc_stored = crc_stored
        self.segment_count = segment_count
        self.groups = groups
        self.size = size

    @property
    def continued(self) -> bool:
        return bool(self.flags & 0x01)

    @property
    def first(self) -> bool:
        return bool(self.flags & 0x02)

    @property
    def last(self) -> bool:
        return bool(self.flags & 0x04)


class _OpusHeadInfo(object):
    __slots__ = ("version", "channels", "pre_skip", "input_sample_rate",
                 "output_gain", "mapping_family")

    def __init__(self, version: int, channels: int, pre_skip: int,
                 input_sample_rate: int, output_gain: int,
                 mapping_family: int):
        self.version = version
        self.channels = channels
        self.pre_skip = pre_skip
        self.input_sample_rate = input_sample_rate
        self.output_gain = output_gain
        self.mapping_family = mapping_family


def _parse_opus_head(packet: bytes) -> _OpusHeadInfo:
    if len(packet) < 19 or packet[:8] != OPUS_HEAD_MAGIC:
        raise OggOpusTrackError(
            "invalid OpusHead packet: %d bytes, prefix %r"
            % (len(packet), packet[:8]),
            offset=None, serial=None, reason="invalid_opus_head")
    version = packet[8]
    channels = packet[9]
    pre_skip = struct.unpack_from("<H", packet, 10)[0]
    input_rate = struct.unpack_from("<I", packet, 12)[0]
    output_gain = struct.unpack_from("<h", packet, 16)[0]
    mapping_family = packet[18]
    if (version >> 4) != 0:
        raise OggOpusTrackError(
            "unsupported OpusHead version major %d" % (version >> 4),
            offset=None, serial=None, reason="unsupported_opus_version")
    if channels not in (1, 2):
        raise OggOpusTrackError(
            "OpusHead declares %d channels; only mono (1) and stereo (2) "
            "mapping-family-0 tracks are accepted" % channels,
            offset=None, serial=None, reason="unsupported_channels")
    if mapping_family != 0:
        raise OggOpusTrackError(
            "OpusHead channel mapping family is %d; only family 0 is "
            "accepted" % mapping_family,
            offset=None, serial=None, reason="unsupported_mapping_family")
    return _OpusHeadInfo(version, channels, pre_skip, input_rate,
                         output_gain, mapping_family)


# ---------------------------------------------------------------------------
# Delivered track
# ---------------------------------------------------------------------------


class OggOpusTrack(object):
    """A verified logical Opus track delivered as a standalone Ogg file.

    The :attr:`data` bytes are the original pages of the track copied
    verbatim (same serial, sequence numbers, lacing, packets, tags,
    granule positions and CRCs).  Writing them to a ``.opus``/``.ogg``
    file yields a standard Ogg Opus file that Mutagen and any Ogg Opus
    decoder can read.

    Attributes:
        serial (int): Original logical stream serial number.
        data (bytes): Complete standalone Ogg Opus file bytes.
        start_offset (int): Input offset of the track's BOS page.
        page_count (int): Number of Ogg pages belonging to the track.
        audio_packet_count (int): Number of Opus audio packets.
        channels (int): 1 (mono) or 2 (stereo).
        pre_skip (int): OpusHead pre-skip in 48 kHz samples.
        input_sample_rate (int): OpusHead original input rate (informational).
        output_gain (int): OpusHead output gain.
        mapping_family (int): Channel mapping family (always 0).
        head_version (int): OpusHead version byte.
        final_granule (int): Granule position of the EOS page.
        valid_samples (int): Valid 48 kHz samples
            (``final_granule - pre_skip``), including the original start
            skip and end trimming as encoded.
        duration (float): ``valid_samples / 48000`` seconds.
        nominal_samples (int): Sum of TOC-derived packet durations.
        packet_durations (tuple[int]): Per-audio-packet durations at 48 kHz.
        tags_present (bool): Whether an OpusTags packet was seen.
    """

    def __init__(self, serial: int, data: bytes, *, start_offset: int,
                 page_count: int, audio_packet_count: int,
                 channels: int, pre_skip: int, input_sample_rate: int,
                 output_gain: int, mapping_family: int, head_version: int,
                 final_granule: int, valid_samples: int,
                 nominal_samples: int, packet_durations: Tuple[int, ...],
                 tags_present: bool,
                 tags_packet: Optional[bytes] = None):
        self.serial = serial
        self.data = data
        self.start_offset = start_offset
        self.page_count = page_count
        self.audio_packet_count = audio_packet_count
        self.channels = channels
        self.pre_skip = pre_skip
        self.input_sample_rate = input_sample_rate
        self.output_gain = output_gain
        self.mapping_family = mapping_family
        self.head_version = head_version
        self.final_granule = final_granule
        self.valid_samples = valid_samples
        self.nominal_samples = nominal_samples
        self.packet_durations = packet_durations
        self.tags_present = tags_present
        # The complete reassembled OpusTags packet (magic included), when
        # available.  Used to parse tags without rescanning the extract.
        self.tags_packet = tags_packet
        self._opus = None
        self._tags = None

    @property
    def duration(self) -> float:
        """Playback duration in seconds at 48 kHz after pre-skip/trim."""

        return self.valid_samples / float(OPUS_SAMPLE_RATE)

    @property
    def length(self) -> float:
        """Alias for :attr:`duration`, matching ``OggOpusInfo.length``."""

        return self.duration

    def to_bytes(self) -> bytes:
        """Return the standalone Ogg Opus file bytes."""

        return self.data

    def __bytes__(self) -> bytes:
        return self.data

    def write(self, filename: str) -> str:
        """Write the standalone Ogg Opus file to ``filename``."""

        with open(filename, "wb") as fileobj:
            fileobj.write(self.data)
        return filename

    def open(self):
        """Open the delivered bytes with :class:`mutagen.oggopus.OggOpus`.

        Returns an :class:`mutagen.oggopus.OggOpus` instance whose
        ``.tags`` and ``.info`` describe the extracted track exactly as
        the original single-file reader would.
        """

        from mutagen.oggopus import OggOpus
        return OggOpus(BytesIO(self.data))

    @property
    def tags(self):
        """The :class:`mutagen._vorbis.VCommentDict` tags, or ``None``.

        The tags are preserved verbatim inside :attr:`data`; this
        convenience property parses the reassembled OpusTags packet
        directly (falling back to the standard Ogg Opus reader).
        """

        if self._tags is not None:
            return self._tags
        if not self.tags_present:
            return None
        if self.tags_packet is not None:
            try:
                from mutagen._vorbis import VCommentDict
                self._tags = VCommentDict(
                    BytesIO(self.tags_packet[8:]), framing=False)
                return self._tags
            except Exception:
                self._tags = None
        if self._opus is None:
            self._opus = self.open()
        self._tags = self._opus.tags
        return self._tags

    @property
    def info(self):
        """The :class:`mutagen.oggopus.OggOpusInfo` for the extracted file."""

        if self._opus is None:
            self._opus = self.open()
        return self._opus.info

    def __repr__(self) -> str:
        return ("<OggOpusTrack serial=%d channels=%d pages=%d packets=%d "
                "valid_samples=%d duration=%.3fs>" % (
                    self.serial, self.channels, self.page_count,
                    self.audio_packet_count, self.valid_samples,
                    self.duration))


# ---------------------------------------------------------------------------
# Per-track state
# ---------------------------------------------------------------------------


class _TrackState(object):
    __slots__ = ("serial", "first_offset", "last_page_offset",
                 "seq_expected", "pages", "pending_chunks",
                 "head", "tags_seen", "tags_packet", "audio_packet_count",
                 "packet_durations", "nominal_samples",
                 "last_audio_packet_duration", "last_granule",
                 "eos_granule", "delivered", "failed", "error", "track")

    def __init__(self, serial: int, first_offset: int):
        self.serial = serial
        self.first_offset = first_offset
        self.last_page_offset = first_offset
        self.seq_expected = 0
        self.pages: List[bytes] = []
        self.pending_chunks: Optional[List[bytes]] = None
        self.head: Optional[_OpusHeadInfo] = None
        self.tags_seen = False
        self.tags_packet: Optional[bytes] = None
        self.audio_packet_count = 0
        self.packet_durations: List[int] = []
        self.nominal_samples = 0
        self.last_audio_packet_duration = 0
        self.last_granule = 0
        self.eos_granule: Optional[int] = None
        self.delivered = False
        self.failed = False
        self.error: Optional[OggOpusTrackError] = None
        self.track: Optional[OggOpusTrack] = None


# ---------------------------------------------------------------------------
# Receiver
# ---------------------------------------------------------------------------


class OggOpusMultiTrackReceiver(object):
    """Incremental multi-track Ogg Opus receiver/verifier/splitter.

    Feed consecutive chunks of one Ogg multiplex group with
    :meth:`feed`; chunk boundaries may fall anywhere inside a page or
    packet.  Call :meth:`finish` when the upload is complete.  Verified
    tracks become available in :attr:`tracks` (and via
    :meth:`get_track`) as soon as their EOS page is verified -- you do
    not need to call :meth:`finish` first.

    Args:
        raise_on_error: If true, recording-wide page errors (bad
            capture, truncation, CRC) raise from :meth:`feed` or
            :meth:`finish`.  Per-track errors are always collected in
            :attr:`errors` so the other tracks can be delivered.
        on_deliver: Optional callback ``callback(track)`` invoked when a
            track is delivered.
        on_error: Optional callback ``callback(error)`` invoked for every
            reported error.
    """

    def __init__(self, *, raise_on_error: bool = False,
                 on_deliver: Optional[Callable[[OggOpusTrack], None]] = None,
                 on_error: Optional[Callable[[MultiTrackOggOpusError],
                                             None]] = None):
        self._raise_on_error = bool(raise_on_error)
        self._on_deliver = on_deliver
        self._on_error = on_error
        self.reset()

    # -- lifecycle --------------------------------------------------------

    def reset(self) -> "OggOpusMultiTrackReceiver":
        """Clear all state and start receiving a new recording.

        The receiver object (and therefore the same process) can be
        reused after a bad recording.
        """

        self._buf = bytearray()
        self._buf_offset = 0
        self._tracks: Dict[int, _TrackState] = {}
        self._delivered: Dict[int, OggOpusTrack] = {}
        self._delivered_list: List[OggOpusTrack] = []
        self._errors: List[OggOpusTrackError] = []
        self.fatal_error: Optional[OggPageIngestError] = None
        self._aborted = False
        self._finished = False
        return self

    def __enter__(self) -> "OggOpusMultiTrackReceiver":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.finish()

    # -- status ------------------------------------------------------------

    @property
    def tracks(self) -> Dict[int, OggOpusTrack]:
        """Mapping of original serial number to delivered track."""

        return self._delivered

    @property
    def delivered(self) -> List[OggOpusTrack]:
        """Delivered tracks in delivery order."""

        return list(self._delivered_list)

    @property
    def errors(self) -> List[OggOpusTrackError]:
        """All per-track verification errors in detection order."""

        return list(self._errors)

    @property
    def track_errors(self) -> List[OggOpusTrackError]:
        """Alias for :attr:`errors`."""

        return self.errors

    @property
    def all_errors(self) -> List[MultiTrackOggOpusError]:
        """Every reported error: per-track errors plus the recording-wide
        page error (if any)."""

        errors: List[MultiTrackOggOpusError] = list(self._errors)
        if self.fatal_error is not None:
            errors.append(self.fatal_error)
        return errors

    @property
    def error(self) -> Optional[OggPageIngestError]:
        """The recording-wide page error, if this recording was aborted."""

        return self.fatal_error

    @property
    def finished(self) -> bool:
        """Whether :meth:`finish` has been called."""

        return self._finished

    @property
    def aborted(self) -> bool:
        """Whether a recording-wide page error stopped this recording."""

        return self._aborted

    def serials(self) -> List[int]:
        """Serial numbers of all tracks seen so far (including bad)."""

        return list(self._tracks.keys())

    def get_track(self, serial: int) -> OggOpusTrack:
        """Return the delivered track for ``serial``.

        Raises:
            KeyError: if no verified track with that serial has been
                delivered yet.
        """

        try:
            return self._delivered[serial]
        except KeyError:
            raise KeyError(
                "no verified Ogg Opus track delivered for serial %d"
                % serial)

    def get(self, serial: int, default=None):
        """Return the delivered track for ``serial`` or ``default``."""

        return self._delivered.get(serial, default)

    def claim_track(self, serial: int) -> OggOpusTrack:
        """Retrieve and remove the delivered track for ``serial``."""

        return self._delivered.pop(serial)

    def __getitem__(self, serial: int) -> OggOpusTrack:
        return self.get_track(serial)

    def __contains__(self, serial: object) -> bool:
        return serial in self._delivered

    def __iter__(self):
        return iter(self._delivered)

    def write_tracks(self, outdir: str = ".",
                     pattern: str = "%(serial)d.opus") -> List[str]:
        """Write every delivered track into ``outdir``.

        ``pattern`` supports ``%(serial)d`` and ``%(index)d``.  Returns
        the written filenames in delivery order.
        """

        import os
        if not os.path.isdir(outdir):
            os.makedirs(outdir, exist_ok=True)
        paths = []
        for index, track in enumerate(self._delivered_list):
            name = pattern % {"serial": track.serial, "index": index}
            path = os.path.join(outdir, name)
            track.write(path)
            paths.append(path)
        return paths

    # -- feeding -----------------------------------------------------------

    def feed(self, data: bytes) -> List[OggOpusTrack]:
        """Feed the next consecutive chunk of the recording.

        Returns the list of tracks that became fully verified and
        delivered while processing this chunk (usually empty).

        Raises:
            OggPageIngestError: for a bad capture pattern, truncated
                page or CRC failure when ``raise_on_error`` is true;
                otherwise the error is stored in :attr:`fatal_error`.
        """

        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("feed() expects bytes-like data, got %r"
                            % type(data))
        if self._finished:
            raise MultiTrackOggOpusError(
                "receiver has already been finished; call reset() for a "
                "new recording", reason="receiver_finished")
        if self._aborted:
            if self._raise_on_error and self.fatal_error is not None:
                raise self.fatal_error
            return []

        self._buf.extend(bytes(data))
        newly_delivered: List[OggOpusTrack] = []
        try:
            self._process_buffer(newly_delivered)
        except OggPageIngestError as exc:
            self.fatal_error = exc
            self._aborted = True
            self._notify_error(exc)
            if self._raise_on_error:
                raise
        return newly_delivered

    # Alias for callers that prefer a push-style name.
    push = feed

    def finish(self, *, strict: Optional[bool] = None
               ) -> Dict[int, OggOpusTrack]:
        """Signal that no more bytes will arrive and finalize verification.

        Any bytes left in the buffer form a truncated page and are
        reported as :class:`OggPageTruncatedError`.  Tracks that never
        reached a valid EOS page are reported as unfinished and are not
        delivered.

        With ``strict=True`` (or the receiver's ``raise_on_error``) a
        recording-wide error is raised; otherwise it is stored in
        :attr:`fatal_error`.  Returns the delivered ``serial -> track``
        mapping.
        """

        if self._finished:
            return dict(self._delivered)
        self._finished = True
        should_raise = self._raise_on_error if strict is None else strict

        if self._buf and not self._aborted:
            page = None
            try:
                page = self._read_page()
            except OggPageIngestError as exc:
                self.fatal_error = exc
                self._aborted = True
                self._notify_error(exc)
                if should_raise:
                    raise
            if page is not None:
                # A complete page was still buffered (feed() normally
                # drains all complete pages); process it.
                newly: List[OggOpusTrack] = []
                self._dispatch(page, newly)
                del self._buf[:page.size]
                self._buf_offset += page.size
            elif self.fatal_error is None:
                trunc_error = OggPageTruncatedError(
                    "truncated Ogg page body at input offset %d: only %d "
                    "buffered byte(s); the page header or declared body "
                    "is incomplete" % (self._buf_offset, len(self._buf)),
                    offset=self._buf_offset,
                    reason="page_truncated")
                self.fatal_error = trunc_error
                self._aborted = True
                self._notify_error(trunc_error)
                if should_raise:
                    raise trunc_error

        if self.fatal_error is None:
            for state in self._tracks.values():
                if state.delivered or state.failed:
                    continue
                err = OggOpusTrackError(
                    "logical Opus stream serial %d at input offset %d did "
                    "not end with a verified EOS page; the track is "
                    "incomplete and will not be delivered"
                    % (state.serial, state.last_page_offset),
                    offset=state.last_page_offset, serial=state.serial,
                    reason="missing_eos")
                self._fail_track(state, err)

        return dict(self._delivered)

    def close(self) -> Dict[int, OggOpusTrack]:
        """Alias for :meth:`finish`."""

        return self.finish()

    finalize = finish
    complete = finish
    eof = finish
    add_data = feed
    write = feed

    def raise_for_errors(self) -> None:
        """Raise the first recording-wide or per-track error, if any."""

        if self.fatal_error is not None:
            raise self.fatal_error
        if self._errors:
            raise self._errors[0]

    # -- internals ----------------------------------------------------------

    def _notify_error(self, error: MultiTrackOggOpusError) -> None:
        if self._on_error is not None:
            try:
                self._on_error(error)
            except Exception:
                # A reporting callback must not break ingestion.
                pass

    def _add_track_error(self, state: _TrackState,
                         error: OggOpusTrackError) -> None:
        self._errors.append(error)
        state.error = error
        self._notify_error(error)

    def _fail_track(self, state: _TrackState,
                    error: OggOpusTrackError) -> None:
        state.failed = True
        self._add_track_error(state, error)

    def _process_buffer(self, newly_delivered: List[OggOpusTrack]) -> None:
        while True:
            page = self._read_page()
            if page is None:
                return
            self._dispatch(page, newly_delivered)
            del self._buf[:page.size]
            self._buf_offset += page.size

    def _read_page(self) -> Optional[_ParsedPage]:
        """Parse one complete page from the front of the buffer.

        Returns ``None`` when more bytes are needed.  Raises
        :class:`OggPageIngestError` for bad capture/version/CRC.
        """

        buf = self._buf
        start = self._buf_offset

        if len(buf) < 4:
            return None
        if bytes(buf[:4]) != OGGS_CAPTURE:
            got = bytes(buf[:min(4, len(buf))])
            raise OggCapturePatternError(
                "bad Ogg capture pattern at input offset %d: expected "
                "%r but found %r" % (start, OGGS_CAPTURE, got),
                offset=start, reason="bad_capture_pattern")

        if len(buf) < PAGE_HEADER_SIZE:
            return None

        version = buf[4]
        flags = buf[5]
        granule = struct.unpack_from("<q", buf, 6)[0]
        serial = struct.unpack_from("<I", buf, 14)[0]
        sequence = struct.unpack_from("<I", buf, 18)[0]
        crc_stored = struct.unpack_from("<I", buf, 22)[0]
        segment_count = buf[26]

        lacing_end = PAGE_HEADER_SIZE + segment_count
        if len(buf) < lacing_end:
            return None

        lacing = list(buf[PAGE_HEADER_SIZE:lacing_end])
        body_length = sum(lacing)
        total_size = lacing_end + body_length
        if len(buf) < total_size:
            return None

        raw = bytes(buf[:total_size])

        if version != 0:
            raise OggPageVersionError(
                "unsupported Ogg stream structure version %d at input "
                "offset %d (serial %d, sequence %d)"
                % (version, start, serial, sequence),
                offset=start, serial=serial,
                reason="unsupported_ogg_version")

        zero_crc = raw[:22] + b"\x00\x00\x00\x00" + raw[26:]
        crc_actual = ogg_crc32(zero_crc)
        if crc_actual != crc_stored:
            raise OggPageCrcError(
                "Ogg page CRC checksum failure at input offset %d "
                "(serial %d, sequence %d): stored 0x%08x, computed "
                "0x%08x" % (start, serial, sequence, crc_stored,
                            crc_actual),
                offset=start, serial=serial, reason="crc_mismatch")

        groups = self._build_groups(raw, lacing, lacing_end)
        return _ParsedPage(
            raw=raw, offset=start, version=version, flags=flags,
            granule=granule, serial=serial, sequence=sequence,
            crc_stored=crc_stored, segment_count=segment_count,
            groups=groups, size=total_size)

    @staticmethod
    def _build_groups(raw: bytes, lacing: List[int],
                      lacing_end: int) -> List[_PageGroup]:
        groups: List[_PageGroup] = []
        group_length = 0
        group_start = lacing_end
        for length in lacing:
            group_length += length
            if length < 255:
                chunk = raw[group_start:group_start + group_length]
                groups.append(_PageGroup(chunk, True))
                group_start += group_length
                group_length = 0
        if group_length:
            # The final lacing run ended with 255: the last packet on
            # this page is incomplete and continues on the next page.
            chunk = raw[group_start:group_start + group_length]
            groups.append(_PageGroup(chunk, False))
        return groups

    def _dispatch(self, page: _ParsedPage,
                  newly_delivered: List[OggOpusTrack]) -> None:
        serial = page.serial
        state = self._tracks.get(serial)
        if state is None:
            state = _TrackState(serial, page.offset)
            self._tracks[serial] = state

        if state.failed:
            return

        if state.delivered:
            # The track was already delivered at its EOS page.  Later
            # pages (invalid in a well-formed stream) are reported but
            # can not withdraw the delivered recording.
            err = OggOpusTrackError(
                "page sequence %d for serial %d at input offset %d arrives "
                "after the track's EOS page; the already delivered track "
                "is unchanged" % (page.sequence, serial, page.offset),
                offset=page.offset, serial=serial,
                reason="page_after_eos")
            self._add_track_error(state, err)
            return

        if page.sequence != state.seq_expected:
            self._fail_track(state, OggOpusTrackError(
                "page sequence gap for serial %d at input offset %d: "
                "expected page sequence %d but received %d"
                % (serial, page.offset, state.seq_expected,
                   page.sequence),
                offset=page.offset, serial=serial,
                reason="sequence_gap"))
            return
        state.seq_expected += 1
        state.last_page_offset = page.offset

        if page.sequence == 0 and not page.first:
            self._fail_track(state, OggOpusTrackError(
                "first page of serial %d at input offset %d is missing "
                "the BOS (start-of-stream) flag; tracks must begin at "
                "their own stream head" % (serial, page.offset),
                offset=page.offset, serial=serial,
                reason="missing_bos"))
            return

        if page.sequence != 0 and page.first:
            self._fail_track(state, OggOpusTrackError(
                "BOS flag set on sequence %d of serial %d at input "
                "offset %d; only sequence 0 may start a logical stream"
                % (page.sequence, serial, page.offset),
                offset=page.offset, serial=serial,
                reason="unexpected_bos"))
            return

        pending = state.pending_chunks is not None
        if bool(page.continued) != pending:
            if page.continued:
                reason = "continuation_without_pending_packet"
                detail = ("page has the continuation flag but the previous "
                          "page ended with a complete packet")
            else:
                reason = "missing_continuation_flag"
                detail = ("previous page ended with a packet that continues "
                          "here but this page lacks the continuation flag")
            self._fail_track(state, OggOpusTrackError(
                "cross-page continuation error for serial %d at input "
                "offset %d (sequence %d): %s"
                % (serial, page.offset, page.sequence, detail),
                offset=page.offset, serial=serial, reason=reason))
            return

        if page.continued and not page.groups:
            self._fail_track(state, OggOpusTrackError(
                "continued page for serial %d at input offset %d has no "
                "lacing segments" % (serial, page.offset),
                offset=page.offset, serial=serial,
                reason="continuation_without_data"))
            return

        # The page passed Ogg-level and sequence/continuation checks;
        # keep its exact bytes for the extracted output.
        state.pages.append(page.raw)

        page_audio_duration = 0
        try:
            for group in page.groups:
                duration = self._consume_group(state, page, group)
                if duration:
                    page_audio_duration += duration
                    state.last_audio_packet_duration = duration
        except OggOpusTrackError as error:
            self._fail_track(state, error)
            return

        self._check_timing_and_finish(state, page, page_audio_duration,
                                      newly_delivered)

    def _consume_group(self, state: _TrackState, page: _ParsedPage,
                       group: _PageGroup) -> int:
        """Feed one lacing group into the packet reassembler.

        Returns the 48 kHz duration of an audio packet that completed
        with this group (0 for header packets / open groups).
        """

        if state.pending_chunks is not None:
            state.pending_chunks.append(group.chunk)
            if not group.closed:
                return 0
            packet = b"".join(state.pending_chunks)
            state.pending_chunks = None
        elif group.closed:
            packet = group.chunk
        else:
            state.pending_chunks = [group.chunk]
            return 0

        return self._handle_packet(state, page, packet)

    def _handle_packet(self, state: _TrackState, page: _ParsedPage,
                       packet: bytes) -> int:
        serial = state.serial

        # The first completed packet on the sequence-0 BOS page is the
        # Opus identification header.
        if page.sequence == 0 and state.head is None:
            try:
                head = _parse_opus_head(packet)
            except OggOpusTrackError as error:
                error.offset = page.offset
                error.serial = serial
                raise
            state.head = head
            return 0

        if packet.startswith(OPUS_TAGS_MAGIC):
            state.tags_seen = True
            state.tags_packet = packet
            return 0

        if packet.startswith(OPUS_HEAD_MAGIC):
            raise OggOpusTrackError(
                "unexpected OpusHead packet on serial %d at input offset "
                "%d (sequence %d); the identification header must be the "
                "first packet of the BOS page"
                % (serial, page.offset, page.sequence),
                offset=page.offset, serial=serial,
                reason="unexpected_opus_head")

        try:
            info = parse_opus_packet(packet)
        except _OpusFramingError as error:
            raise OggOpusPacketError(
                "malformed Opus packet on serial %d at input offset %d "
                "(page sequence %d, packet %d bytes): %s"
                % (serial, page.offset, page.sequence, len(packet),
                   error.detail or error.reason),
                offset=page.offset, serial=serial,
                reason=error.reason)

        state.audio_packet_count += 1
        state.nominal_samples += info.duration_samples
        state.packet_durations.append(info.duration_samples)
        return info.duration_samples

    def _check_timing_and_finish(
            self, state: _TrackState, page: _ParsedPage,
            page_audio_duration: int,
            newly_delivered: List[OggOpusTrack]) -> None:
        serial = state.serial
        granule = page.granule

        if state.audio_packet_count == 0:
            # Pages before the first audio packet carry only OpusHead /
            # OpusTags and must have granule position zero (RFC 7845 4).
            if granule >= 0 and granule != 0:
                self._fail_track(state, OggOpusTrackError(
                    "header page for serial %d at input offset %d has "
                    "granule position %d; header pages must use 0"
                    % (serial, page.offset, granule),
                    offset=page.offset, serial=serial,
                    reason="header_granule_nonzero"))
            return

        if granule < 0:
            # -1 means "no granule position": legal only for a page that
            # is entirely spanned by one packet completing later.
            if page_audio_duration > 0:
                self._fail_track(state, OggOpusTrackError(
                    "audio page for serial %d at input offset %d "
                    "(sequence %d) has granule position -1 but completes "
                    "%d samples of audio packets"
                    % (serial, page.offset, page.sequence,
                       page_audio_duration),
                    offset=page.offset, serial=serial,
                    reason="missing_granule_position"))
            return

        previous_granule = state.last_granule

        if page.last:
            kept = granule - previous_granule
            if kept < 0:
                self._fail_track(state, OggOpusTrackError(
                    "playback sample position goes backwards on the EOS "
                    "page of serial %d at input offset %d: previous "
                    "granule %d, EOS granule %d"
                    % (serial, page.offset, previous_granule, granule),
                    offset=page.offset, serial=serial,
                    reason="granule_regression"))
                return
            if kept > page_audio_duration:
                self._fail_track(state, OggOpusTrackError(
                    "EOS granule for serial %d at input offset %d "
                    "indicates %d kept samples but the packets completing "
                    "on the EOS page contain only %d samples"
                    % (serial, page.offset, kept, page_audio_duration),
                    offset=page.offset, serial=serial,
                    reason="granule_exceeds_packet_duration"))
                return
            if state.head is not None and granule < state.head.pre_skip:
                self._fail_track(state, OggOpusTrackError(
                    "EOS granule %d for serial %d at input offset %d is "
                    "smaller than the OpusHead pre-skip %d"
                    % (granule, serial, page.offset,
                       state.head.pre_skip),
                    offset=page.offset, serial=serial,
                    reason="granule_below_pre_skip"))
                return
            discarded = page_audio_duration - kept
            if page_audio_duration > 0 and \
                    discarded > state.last_audio_packet_duration:
                self._fail_track(state, OggOpusTrackError(
                    "end trimming on the EOS page of serial %d at input "
                    "offset %d discards %d samples, more than the %d "
                    "samples decoded from the last packet"
                    % (serial, page.offset, discarded,
                       state.last_audio_packet_duration),
                    offset=page.offset, serial=serial,
                    reason="end_trim_exceeds_last_packet"))
                return

            if state.pending_chunks is not None:
                self._fail_track(state, OggOpusTrackError(
                    "EOS page of serial %d at input offset %d ends with a "
                    "packet that is still incomplete"
                    % (serial, page.offset),
                    offset=page.offset, serial=serial,
                    reason="unfinished_packet_at_eos"))
                return

            state.last_granule = granule
            state.eos_granule = granule
            self._deliver(state, newly_delivered)
            return

        expected = previous_granule + page_audio_duration
        if granule != expected:
            self._fail_track(state, OggOpusTrackError(
                "playback sample position does not match packet duration "
                "for serial %d at input offset %d (page sequence %d): "
                "granule %d, expected %d (previous granule %d + %d samples "
                "from packets completing on this page)"
                % (serial, page.offset, page.sequence, granule, expected,
                   previous_granule, page_audio_duration),
                offset=page.offset, serial=serial,
                reason="granule_mismatch"))
            return
        state.last_granule = granule

    def _deliver(self, state: _TrackState,
                 newly_delivered: List[OggOpusTrack]) -> None:
        head = state.head
        assert head is not None
        final_granule = state.eos_granule if state.eos_granule is not None \
            else state.last_granule
        valid_samples = final_granule - head.pre_skip
        track = OggOpusTrack(
            serial=state.serial,
            data=b"".join(state.pages),
            start_offset=state.first_offset,
            page_count=len(state.pages),
            audio_packet_count=state.audio_packet_count,
            channels=head.channels,
            pre_skip=head.pre_skip,
            input_sample_rate=head.input_sample_rate,
            output_gain=head.output_gain,
            mapping_family=head.mapping_family,
            head_version=head.version,
            final_granule=final_granule,
            valid_samples=valid_samples,
            nominal_samples=state.nominal_samples,
            packet_durations=tuple(state.packet_durations),
            tags_present=state.tags_seen,
            tags_packet=state.tags_packet)
        state.delivered = True
        state.track = track
        self._delivered[track.serial] = track
        self._delivered_list.append(track)
        newly_delivered.append(track)
        if self._on_deliver is not None:
            try:
                self._on_deliver(track)
            except Exception:
                pass


# Descriptive aliases for callers that prefer another naming convention.
MultiTrackOggOpusReceiver = OggOpusMultiTrackReceiver
OggOpusReceiver = OggOpusMultiTrackReceiver
OggOpusMultiTrack = OggOpusMultiTrackReceiver
MultiTrackOggOpus = OggOpusMultiTrackReceiver
OggOpusMultiTrackReader = OggOpusMultiTrackReceiver
MultiTrackOggOpusReader = OggOpusMultiTrackReceiver
OggOpusMultiTrackSplitter = OggOpusMultiTrackReceiver
OggOpusSplitter = OggOpusMultiTrackReceiver
OggOpusStreamReceiver = OggOpusMultiTrackReceiver
OggOpusMuxReceiver = OggOpusMultiTrackReceiver
OggOpusMuxReader = OggOpusMultiTrackReceiver
MultiTrackOpusReceiver = OggOpusMultiTrackReceiver
OggMultiTrackOpusReceiver = OggOpusMultiTrackReceiver
OggOpusTrackReader = OggOpusMultiTrackReceiver
OggOpusIngestReceiver = OggOpusMultiTrackReceiver


# ---------------------------------------------------------------------------
# One-shot convenience API
# ---------------------------------------------------------------------------


class OggOpusSplitResult(object):
    """Result of :func:`split_ogg_opus`.

    Attributes:
        tracks (dict[int, OggOpusTrack]): Delivered verified tracks by
            serial.
        errors (list[OggOpusTrackError]): Per-track verification errors.
        fatal_error (OggPageIngestError or None): Recording-wide page
            error, if any.
        receiver: The underlying :class:`OggOpusMultiTrackReceiver`.
    """

    def __init__(self, receiver: OggOpusMultiTrackReceiver):
        self.receiver = receiver
        self.tracks = receiver.tracks
        self.errors = receiver.errors
        self.fatal_error = receiver.fatal_error

    @property
    def all_errors(self) -> List[MultiTrackOggOpusError]:
        """Per-track errors followed by the recording-wide error, if any."""

        return self.receiver.all_errors

    @property
    def error(self) -> Optional[OggPageIngestError]:
        """The recording-wide page error, if any."""

        return self.fatal_error

    @property
    def ok(self) -> bool:
        """True if every seen track was delivered with no errors."""

        return self.fatal_error is None and not self.errors

    @property
    def delivered(self) -> List[OggOpusTrack]:
        """Delivered tracks in delivery order."""

        return self.receiver.delivered

    def get(self, serial: int, default=None):
        return self.tracks.get(serial, default)

    def __getitem__(self, serial: int) -> OggOpusTrack:
        return self.tracks[serial]

    def __contains__(self, serial: object) -> bool:
        return serial in self.tracks

    def __iter__(self):
        return iter(self.tracks)

    def __len__(self) -> int:
        return len(self.tracks)

    def write_tracks(self, outdir: str = ".",
                     pattern: str = "%(serial)d.opus") -> List[str]:
        return self.receiver.write_tracks(outdir, pattern)


def split_ogg_opus(data: bytes, *, raise_on_error: bool = False,
                   on_deliver: Optional[Callable[[OggOpusTrack], None]] = None,
                   on_error: Optional[Callable[[MultiTrackOggOpusError],
                                               None]] = None
                   ) -> OggOpusSplitResult:
    """Split a complete Ogg multiplex group (bytes) into verified tracks.

    This is a convenience wrapper around
    :class:`OggOpusMultiTrackReceiver` for callers that already have the
    whole recording in memory.  Streaming callers should use the
    receiver directly and feed chunks.
    """

    receiver = OggOpusMultiTrackReceiver(
        raise_on_error=raise_on_error,
        on_deliver=on_deliver, on_error=on_error)
    receiver.feed(bytes(data))
    receiver.finish()
    return OggOpusSplitResult(receiver)


split_multi_track_oggopus = split_ogg_opus
read_multi_track_oggopus = split_ogg_opus


def split_ogg_opus_file(filename: str, *, chunk_size: int = 65536,
                        raise_on_error: bool = False,
                        on_deliver: Optional[Callable[[OggOpusTrack],
                                                      None]] = None,
                        on_error: Optional[Callable[[MultiTrackOggOpusError],
                                                    None]] = None
                        ) -> OggOpusSplitResult:
    """Read an Ogg file in chunks through the streaming receiver."""

    receiver = OggOpusMultiTrackReceiver(
        raise_on_error=raise_on_error,
        on_deliver=on_deliver, on_error=on_error)
    with open(filename, "rb") as fileobj:
        while True:
            chunk = fileobj.read(chunk_size)
            if not chunk:
                break
            receiver.feed(chunk)
    receiver.finish()
    return OggOpusSplitResult(receiver)


# ---------------------------------------------------------------------------
# Command line: python -m mutagen.oggopus_multitrack INPUT [--outdir DIR]
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="python -m mutagen.oggopus_multitrack",
        description="Verify and split a multi-track Ogg Opus multiplex "
                    "group into standalone per-serial Ogg Opus files.")
    parser.add_argument("input", help="input Ogg Opus file")
    parser.add_argument("--outdir", default=".",
                        help="directory for extracted tracks (default: .)")
    parser.add_argument("--pattern", default="%(serial)d.opus",
                        help="output filename pattern with %% (serial)d / "
                             "%%(index)d (default: %%(serial)d.opus)")
    parser.add_argument("--chunk-size", type=int, default=65536,
                        help="feed chunk size in bytes (default: 65536)")
    args = parser.parse_args(argv)

    result = split_ogg_opus_file(
        args.input, chunk_size=args.chunk_size)
    paths = result.write_tracks(args.outdir, args.pattern)

    for track, path in zip(result.receiver.delivered, paths):
        vendor = ""
        try:
            tags = track.tags
            if tags is not None and tags.vendor:
                vendor = " vendor=%r" % tags.vendor
        except Exception:
            pass
        print("serial=%d channels=%d samples=%d duration=%.3fs "
              "pages=%d -> %s%s" % (
                  track.serial, track.channels, track.valid_samples,
                  track.duration, track.page_count, path, vendor))

    for error in result.errors:
        print("TRACK ERROR: %s" % error, file=sys.stderr)
    if result.fatal_error is not None:
        print("RECORDING ERROR: %s" % result.fatal_error, file=sys.stderr)
        return 1
    if result.errors:
        return 2
    if not result.tracks:
        print("no Opus tracks delivered", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))

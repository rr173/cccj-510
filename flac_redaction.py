"""Sample-accurate FLAC redaction (muting of arbitrary sample intervals).

This module implements the missing piece described in the task: given a
native 16-bit mono/stereo FLAC recording with intact stream metadata and a
set of half-open sample intervals ``[start, end)``, produce a *standard* FLAC
copy in which every requested sample (all channels) is zero while every other
sample is preserved sample-for-sample.

The important part is the verification policy.  Every audio frame is parsed
independently and checked with its CRC-8 header checksum and CRC-16 frame
checksum; subframes are fully decoded (constant / verbatim / fixed / LPC with
partitioned Rice residuals).  Frames that cannot be verified (CRC errors,
illegal subframes, truncated data, ...) define *unverifiable sample ranges*.

* If every unverifiable sample lies inside one of the requested mute
  intervals, a complete full-duration copy is still published (those samples
  would be zero anyway).
* If any sample that has to be preserved is unverifiable, publication is
  refused with :class:`UnverifiableSamplesError`, carrying the affected file
  byte ranges and the non-preservable sample intervals.

The destination is published atomically (temp file in the destination
directory + ``os.replace``).  All parsing, decoding, verification and
encoding happens before any filesystem mutation, so a failure leaves an
already existing destination byte-for-byte untouched and never creates a
previously absent destination.  The module is fully stateless across calls,
so the same Python process can publish several recordings in a row.

Only the Python standard library is used.
"""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from array import array

__all__ = [
    "mute_sample_intervals",
    "redact_flac",
    "redact",
    "mute_flac",
    "silence_sample_intervals",
    "apply_mute_intervals",
    "mute_ranges",
    "FlacRedactor",
    "analyze_flac",
    "FlacRedactionError",
    "RedactionError",
    "FlacMuteError",
    "InvalidFlacError",
    "FlacFormatError",
    "UnverifiableSamplesError",
    "FlacVerificationError",
    "UnverifiableAudioError",
    "CorruptFrameError",
    "PublishError",
    "RedactionResult",
    "Gap",
    "FrameReport",
    "main",
]

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class FlacRedactionError(Exception):
    """Base class for all redaction failures.

    Attributes:
        byte_ranges: Half-open ``(start, end)`` file byte ranges involved.
        sample_ranges: Half-open ``(start, end)`` per-channel sample ranges.
        details: Human/machine readable per-problem records.
    """

    def __init__(self, message, byte_ranges=(), sample_ranges=(), details=()):
        super().__init__(message)
        self.byte_ranges = [tuple(r) for r in byte_ranges]
        self.sample_ranges = [tuple(r) for r in sample_ranges]
        self.details = list(details)

    @property
    def byte_positions(self):
        """Start offset of every reported byte range."""
        return [int(r[0]) for r in self.byte_ranges]

    @property
    def byte_offsets(self):
        return self.byte_positions

    @property
    def offsets(self):
        """Alias for :attr:`byte_positions`."""
        return self.byte_positions

    @property
    def byte_intervals(self):
        return list(self.byte_ranges)

    @property
    def sample_intervals(self):
        """Alias for :attr:`sample_ranges`."""
        return list(self.sample_ranges)


class InvalidFlacError(FlacRedactionError):
    """The input is not a supported native FLAC (or its metadata is bad)."""


class UnverifiableSamplesError(FlacRedactionError):
    """Some samples that must be preserved could not be verified.

    ``sample_ranges`` holds exactly the sample intervals that cannot be kept
    (the unverifiable ranges minus the requested mute coverage).
    ``byte_ranges`` holds the corresponding file byte regions.
    """


class PublishError(FlacRedactionError):
    """The output copy could not be written atomically."""


# ---------------------------------------------------------------------------
# Small helpers: CRC, coded numbers, interval merging
# ---------------------------------------------------------------------------


def _build_crc8_table(poly=0x07):
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c << 1) ^ poly) & 0xFF if c & 0x80 else (c << 1) & 0xFF
        table.append(c)
    return tuple(table)


def _build_crc16_table(poly=0x8005):
    table = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ poly) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        table.append(c)
    return tuple(table)


_CRC8_TABLE = _build_crc8_table()
_CRC16_TABLE = _build_crc16_table()


def crc8(data):
    """FLAC CRC-8 (poly 0x07, init 0)."""
    c = 0
    for b in data:
        c = _CRC8_TABLE[c ^ b]
    return c


def crc16(data):
    """FLAC CRC-16 (poly 0x8005, init 0, no reflection/xorout)."""
    c = 0
    for b in data:
        c = ((c << 8) & 0xFFFF) ^ _CRC16_TABLE[((c >> 8) ^ b) & 0xFF]
    return c


class _HeaderError(Exception):
    pass


class _DecodeError(Exception):
    pass


def read_coded_number(data, pos, end):
    """Decode a FLAC UTF-8-like coded number (RFC 9639 Table 18).

    Returns ``(value, new_pos)``.  Raises :class:`_HeaderError` on malformed
    or truncated codes.
    """
    if pos >= end:
        raise _HeaderError("truncated coded number")
    first = data[pos]
    if not (first & 0x80):
        return first, pos + 1

    leading = 0
    mask = 0x80
    while first & mask:
        leading += 1
        mask >>= 1
        if leading > 8:
            raise _HeaderError("invalid coded number leading byte 0x%02x" % first)

    if leading == 7:
        # 0b11111110 form: seven bytes, six continuation bytes carry 36 bits.
        length = 7
        payload_bits = 0
    elif leading == 8:
        raise _HeaderError("invalid coded number leading byte 0x%02x" % first)
    else:
        length = leading
        payload_bits = 8 - leading - 1

    if pos + length > end:
        raise _HeaderError("coded number extends past end of file")

    value = first & ((1 << payload_bits) - 1) if payload_bits else 0
    for i in range(1, length):
        b = data[pos + i]
        if (b & 0xC0) != 0x80:
            raise _HeaderError("bad continuation byte 0x%02x in coded number" % b)
        value = (value << 6) | (b & 0x3F)
    return value, pos + length


def encode_coded_number(value):
    """Encode a non-negative integer as a FLAC coded number."""
    if value < 0x80:
        return struct.pack(">B", value)
    if value < 0x800:
        return bytes((0xC0 | (value >> 6), 0x80 | (value & 0x3F)))
    if value < 0x10000:
        return bytes((0xE0 | (value >> 12),
                      0x80 | ((value >> 6) & 0x3F),
                      0x80 | (value & 0x3F)))
    if value < 0x200000:
        return bytes((0xF0 | (value >> 18),
                      0x80 | ((value >> 12) & 0x3F),
                      0x80 | ((value >> 6) & 0x3F),
                      0x80 | (value & 0x3F)))
    if value < 0x4000000:
        return bytes((0xF8 | (value >> 24),
                      0x80 | ((value >> 18) & 0x3F),
                      0x80 | ((value >> 12) & 0x3F),
                      0x80 | ((value >> 6) & 0x3F),
                      0x80 | (value & 0x3F)))
    if value < 0x80000000:
        return bytes((0xFC | (value >> 30),
                      0x80 | ((value >> 24) & 0x3F),
                      0x80 | ((value >> 18) & 0x3F),
                      0x80 | ((value >> 12) & 0x3F),
                      0x80 | ((value >> 6) & 0x3F),
                      0x80 | (value & 0x3F)))
    if value < (1 << 36):
        out = bytearray(b"\xfe")
        for shift in (30, 24, 18, 12, 6, 0):
            out.append(0x80 | ((value >> shift) & 0x3F))
        return bytes(out)
    raise ValueError("coded number out of 36-bit range: %r" % value)


def normalize_intervals(intervals, total_samples):
    """Validate and merge half-open ``[start, end)`` intervals.

    Returns a sorted list of disjoint merged intervals.  Overlapping and
    touching intervals are merged.  A bare ``(start, end)`` pair of ints is
    accepted as a single interval for convenience.
    """
    if intervals is None:
        raise ValueError("intervals must be a non-empty iterable of (start, end) pairs")

    if (isinstance(intervals, tuple) and len(intervals) == 2
            and _is_int(intervals[0]) and _is_int(intervals[1])):
        raw = [intervals]
    else:
        try:
            raw = list(intervals)
        except TypeError as exc:
            raise TypeError("intervals must be an iterable of (start, end) pairs") from exc

    if not raw:
        raise ValueError("at least one mute interval is required")

    normalized = []
    for item in raw:
        if isinstance(item, (str, bytes)) or not hasattr(item, "__len__"):
            raise TypeError("each interval must be a (start, end) pair, got %r" % (item,))
        try:
            start, end = item[0], item[1]
        except (IndexError, KeyError, TypeError) as exc:
            raise TypeError("each interval must be a (start, end) pair, got %r" % (item,)) from exc
        if not (_is_int(start) and _is_int(end)):
            raise TypeError("interval endpoints must be integers, got %r" % (item,))
        start = int(start)
        end = int(end)
        if start < 0 or end > total_samples or start >= end:
            raise ValueError(
                "interval [%d, %d) is outside the valid half-open range "
                "[0, %d) of the recording" % (start, end, total_samples))
        normalized.append((start, end))

    normalized.sort()
    merged = []
    for start, end in normalized:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def merge_ranges(ranges):
    """Merge a list of possibly overlapping half-open ranges."""
    ordered = sorted((int(a), int(b)) for a, b in ranges if b > a)
    merged = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def complement_ranges(covered, total):
    """Complement of ``covered`` (merged ranges) inside ``[0, total)``."""
    out = []
    cursor = 0
    for start, end in merge_ranges(covered):
        if start > cursor:
            out.append((cursor, start))
        if end > cursor:
            cursor = end
    if cursor < total:
        out.append((cursor, total))
    return out


def subtract_coverage(ranges, covered):
    """Return the parts of ``ranges`` not covered by the merged ``covered``."""
    covered = merge_ranges(covered)
    required = []
    for r0, r1 in ranges:
        cursor = r0
        for c0, c1 in covered:
            if c1 <= cursor:
                continue
            if c0 >= r1:
                break
            if c0 > cursor:
                required.append((cursor, min(c0, r1)))
            if c1 > cursor:
                cursor = c1
            if cursor >= r1:
                break
        if cursor < r1:
            required.append((cursor, r1))
    return merge_ranges(required)


# ---------------------------------------------------------------------------
# Metadata / frame header parsing
# ---------------------------------------------------------------------------

BLOCK_SIZE_TABLE = {
    1: 192,
    2: 576,
    3: 1152,
    4: 2304,
    5: 4608,
    8: 256,
    9: 512,
    10: 1024,
    11: 2048,
    12: 4096,
    13: 8192,
    14: 16384,
    15: 32768,
}

SAMPLE_RATE_TABLE = {
    1: 88200,
    2: 176400,
    3: 192000,
    4: 8000,
    5: 16000,
    6: 22050,
    7: 24000,
    8: 32000,
    9: 44100,
    10: 48000,
    11: 96000,
}

BITS_PER_SAMPLE_TABLE = {1: 8, 2: 12, 4: 16, 5: 20, 6: 24, 7: 32}


class StreamMetadata:
    __slots__ = ("sample_rate", "channels", "bits_per_sample", "total_samples",
                 "min_block_size", "max_block_size", "md5", "audio_start",
                 "streaminfo_offset", "metadata_end", "flac_base")

    def __init__(self, **kwargs):
        for slot in self.__slots__:
            setattr(self, slot, kwargs.get(slot))

    def __repr__(self):
        return ("StreamMetadata(sr=%r ch=%r bps=%r total=%r audio_start=%r)"
                % (self.sample_rate, self.channels, self.bits_per_sample,
                   self.total_samples, self.audio_start))


def _id3v2_prefix_size(data):
    """Return the size of a leading ID3v2 tag (including header/footer), or 0."""
    if len(data) < 10 or data[:3] != b"ID3":
        return 0
    # ID3v2 header: 'ID3', version major/minor, flags, then 4 synchsafe bytes.
    flags = data[5]
    size = ((data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9])
    total = 10 + size
    if flags & 0x10:  # ID3v2.4 footer present
        total += 10
    return total


def parse_metadata(data):
    """Parse ``fLaC`` + metadata blocks and validate the supported contract."""
    flac_base = _id3v2_prefix_size(data)
    if flac_base and (flac_base + 4 > len(data)
                      or data[flac_base:flac_base + 4] != b"fLaC"):
        raise InvalidFlacError(
            "ID3v2 前缀之后没有 fLaC 签名 / ID3v2 prefix is not followed by "
            "a native FLAC stream",
            byte_ranges=[(flac_base, min(len(data), flac_base + 4))])
    if not flac_base and (len(data) < 4 or data[:4] != b"fLaC"):
        raise InvalidFlacError(
            "不是原生 FLAC：文件缺少 fLaC 签名 / not a native FLAC "
            "(missing 'fLaC' signature)",
            byte_ranges=[(0, min(4, len(data)))])

    off = flac_base + 4
    streaminfo = None
    saw_last = False
    while off + 4 <= len(data):
        header = data[off:off + 4]
        last = bool(header[0] & 0x80)
        block_type = header[0] & 0x7F
        length = int.from_bytes(header[1:4], "big")
        payload_start = off + 4
        payload_end = payload_start + length
        if payload_end > len(data):
            raise InvalidFlacError(
                "FLAC 元数据块被截断 / truncated metadata block type=%d at "
                "byte offset %d (declared length %d, file size %d)"
                % (block_type, off, length, len(data)),
                byte_ranges=[(off, len(data))])

        if block_type == 0:
            if length < 34:
                raise InvalidFlacError(
                    "STREAMINFO 长度不足 34 字节 / STREAMINFO too short at "
                    "byte offset %d" % payload_start,
                    byte_ranges=[(payload_start, payload_end)])
            si = data[payload_start:payload_start + 34]
            min_bs, max_bs = struct.unpack(">HH", si[0:4])
            packed = int.from_bytes(si[10:18], "big")
            sample_rate = packed >> 44
            channels = ((packed >> 41) & 0x07) + 1
            bits_per_sample = ((packed >> 36) & 0x1F) + 1
            total_samples = packed & ((1 << 36) - 1)
            md5 = si[18:34]
            streaminfo = StreamMetadata(
                sample_rate=sample_rate,
                channels=channels,
                bits_per_sample=bits_per_sample,
                total_samples=total_samples,
                min_block_size=min_bs,
                max_block_size=max_bs,
                md5=md5,
                streaminfo_offset=payload_start,
            )

        off = payload_end
        if last:
            saw_last = True
            break

    if not saw_last:
        raise InvalidFlacError(
            "FLAC 元数据没有结束块 / metadata blocks are not terminated "
            "(truncated metadata)",
            byte_ranges=[(4, len(data))])

    if streaminfo is None:
        raise InvalidFlacError(
            "缺少 STREAMINFO 元数据块 / missing STREAMINFO block",
            byte_ranges=[(4, min(len(data), 64))])

    if streaminfo.sample_rate <= 0:
        raise InvalidFlacError("STREAMINFO 声明的采样率为 0 / invalid sample rate")
    if streaminfo.bits_per_sample != 16:
        raise InvalidFlacError(
            "仅支持 16 位输入，实际为 %d 位 / only 16-bit FLAC is supported "
            "(got %d-bit)" % (streaminfo.bits_per_sample,
                               streaminfo.bits_per_sample))
    if streaminfo.channels not in (1, 2):
        raise InvalidFlacError(
            "仅支持单声道或双声道输入，实际为 %d 声道 / only mono or stereo "
            "is supported (got %d channels)"
            % (streaminfo.channels, streaminfo.channels))
    if streaminfo.total_samples == 0:
        raise InvalidFlacError(
            "STREAMINFO 声明的总样本数为 0 / total sample count must be "
            "non-zero")

    streaminfo.audio_start = off
    streaminfo.metadata_end = off
    streaminfo.flac_base = flac_base
    return streaminfo


class FrameHeader:
    __slots__ = ("start", "end", "body_start", "strategy", "block_size",
                 "block_code", "rate_code", "sample_rate", "channel_code",
                 "channels", "decorrelation", "bps_code",
                 "bits_per_sample", "coded_number",
                 "sample_start", "crc8_stored", "crc8_calc", "crc8_ok",
                 "nominal_block")

    def __init__(self):
        for slot in self.__slots__:
            setattr(self, slot, None)


def parse_frame_header(data, off, end, meta):
    """Parse a frame header at ``off``.

    Returns a :class:`FrameHeader` with ``crc8_ok`` set.  Raises
    :class:`_HeaderError` when the bytes are not a plausible header (including
    a failed CRC-8, which the caller treats as a false sync / bad frame).
    """
    if off + 4 > end:
        raise _HeaderError("not enough bytes for frame header at %d" % off)
    if data[off] != 0xFF or data[off + 1] not in (0xF8, 0xF9):
        raise _HeaderError("no frame sync at %d" % off)

    h = FrameHeader()
    h.start = off
    h.strategy = data[off + 1] & 0x01  # 0 = fixed (frame number), 1 = variable
    b1 = data[off + 2]
    b2 = data[off + 3]
    h.block_code = b1 >> 4
    h.rate_code = b1 & 0x0F
    h.channel_code = b2 >> 4
    h.bps_code = (b2 >> 1) & 0x07
    reserved = b2 & 0x01

    if reserved != 0:
        raise _HeaderError("reserved header bit set at %d" % off)
    if h.block_code == 0:
        raise _HeaderError("reserved block size code 0 at %d" % off)
    if h.rate_code == 0x0F:
        raise _HeaderError("invalid sample rate code 15 at %d" % off)
    if h.bps_code == 3:
        raise _HeaderError("reserved bit-depth code 3 at %d" % off)
    if h.channel_code not in (0, 1, 8, 9, 10):
        raise _HeaderError(
            "unsupported channel assignment %d at byte offset %d (only "
            "mono=0 and stereo independent/left-side/right-side/mid-side "
            "codes 1/8/9/10 are accepted)" % (h.channel_code, off))

    p = off + 4
    h.coded_number, p = read_coded_number(data, p, end)

    h.block_size = BLOCK_SIZE_TABLE.get(h.block_code)
    if h.block_code == 6:
        if p + 1 > end:
            raise _HeaderError("truncated uncommon block size at %d" % off)
        h.block_size = data[p] + 1
        p += 1
    elif h.block_code == 7:
        if p + 2 > end:
            raise _HeaderError("truncated uncommon block size at %d" % off)
        h.block_size = struct.unpack(">H", data[p:p + 2])[0] + 1
        p += 2

    if h.rate_code == 0:
        h.sample_rate = meta.sample_rate
    elif h.rate_code in SAMPLE_RATE_TABLE:
        h.sample_rate = SAMPLE_RATE_TABLE[h.rate_code]
    elif h.rate_code == 12:
        if p + 1 > end:
            raise _HeaderError("truncated sample rate at %d" % off)
        h.sample_rate = data[p] * 1000
        p += 1
    elif h.rate_code == 13:
        if p + 2 > end:
            raise _HeaderError("truncated sample rate at %d" % off)
        h.sample_rate = struct.unpack(">H", data[p:p + 2])[0]
        p += 2
    else:  # code 14
        if p + 2 > end:
            raise _HeaderError("truncated sample rate at %d" % off)
        h.sample_rate = struct.unpack(">H", data[p:p + 2])[0] * 10
        p += 2

    # Codes 0 (mono) and 1/8/9/10 (stereo, with optional decorrelation).
    h.channels = 1 if h.channel_code == 0 else 2
    h.decorrelation = {
        0: "independent",
        1: "independent",
        8: "left_side",   # subframe order: left, side
        9: "right_side",  # subframe order: side, right (per RFC 9.1.3)
        10: "mid_side",   # subframe order: mid, side
    }[h.channel_code]
    h.bits_per_sample = (meta.bits_per_sample if h.bps_code == 0
                         else BITS_PER_SAMPLE_TABLE[h.bps_code])

    if h.bits_per_sample != 16:
        raise _HeaderError(
            "frame at %d declares %d-bit samples; only 16-bit supported"
            % (off, h.bits_per_sample))
    if h.channels != meta.channels:
        raise _HeaderError(
            "frame at %d declares %d channels but STREAMINFO declares %d"
            % (off, h.channels, meta.channels))
    if not (1 <= h.block_size <= 65536):
        raise _HeaderError("implausible block size %d at %d"
                           % (h.block_size, off))

    if p + 1 > end:
        raise _HeaderError("truncated CRC-8 at %d" % off)
    h.crc8_stored = data[p]
    h.crc8_calc = crc8(data[off:p])
    h.crc8_ok = (h.crc8_stored == h.crc8_calc)
    h.end = p + 1
    h.body_start = p + 1

    # Map the coded number to a per-channel sample position.
    h.nominal_block = meta.max_block_size or h.block_size
    if h.strategy == 1:
        # Variable blocking: coded number is the first sample index.
        h.sample_start = h.coded_number
    else:
        # Fixed blocking: coded number is the frame index.  In a fixed-block
        # stream every full frame uses the stream block size (STREAMINFO max
        # block size); the final frame may be shorter.
        h.sample_start = h.coded_number * h.nominal_block

    return h


# ---------------------------------------------------------------------------
# Bit reader and subframe decoder
# ---------------------------------------------------------------------------


class BitReader:
    __slots__ = ("data", "end", "pos", "bit")

    def __init__(self, data, start, end=None):
        self.data = data
        self.end = len(data) if end is None else end
        self.pos = start
        self.bit = 0  # bits already consumed inside data[pos], MSB first

    def read_bit(self):
        if self.pos >= self.end:
            raise _DecodeError("bitstream ended unexpectedly")
        value = (self.data[self.pos] >> (7 - self.bit)) & 1
        self.bit += 1
        if self.bit == 8:
            self.bit = 0
            self.pos += 1
        return value

    def read(self, count):
        if count == 0:
            return 0
        value = 0
        while count > 0:
            if self.pos >= self.end:
                raise _DecodeError("bitstream ended while reading %d bits" % count)
            available = 8 - self.bit
            take = count if count < available else available
            chunk = (self.data[self.pos] >> (8 - self.bit - take)) & ((1 << take) - 1)
            value = (value << take) | chunk
            self.bit += take
            count -= take
            if self.bit == 8:
                self.bit = 0
                self.pos += 1
        return value

    def read_signed(self, count):
        if count == 0:
            return 0
        value = self.read(count)
        if value & (1 << (count - 1)):
            value -= 1 << count
        return value

    def align_to_byte(self):
        if self.bit:
            self.bit = 0
            self.pos += 1


def _to_int16_array(values):
    arr = array("h")
    try:
        arr.extend(values)
    except OverflowError as exc:
        raise _DecodeError("decoded sample outside signed 16-bit range") from exc
    return arr


def _decorrelate(header, subframes):
    """Turn decoded coded subframes into per-channel signed-16 arrays.

    Handles independent mono/stereo and the three FLAC stereo decorrelation
    modes (RFC 9639 section 4.2).  ``subframes`` are Python int lists in
    on-wire subframe order; the side subframe is decoded with one extra bit.
    """
    mode = header.decorrelation
    if mode == "independent":
        return [_to_int16_array(sf) for sf in subframes]

    if mode == "left_side":
        # Wire order: left (16-bit), side = L - R (17-bit).
        left = subframes[0]
        side = subframes[1]
        right = [l - s for l, s in zip(left, side)]
        return [_to_int16_array(left), _to_int16_array(right)]

    if mode == "right_side":
        # Wire order: side (17-bit), right (16-bit).
        side = subframes[0]
        right = subframes[1]
        left = [r + s for r, s in zip(right, side)]
        return [_to_int16_array(left), _to_int16_array(right)]

    # mid_side: wire order mid (16-bit), side = L - R (17-bit).
    mid = subframes[0]
    side = subframes[1]
    left = []
    right = []
    for m, s in zip(mid, side):
        restored_sum = (m << 1) + (s & 1)  # recover L + R (odd side -> +1)
        left.append((restored_sum + s) >> 1)
        right.append((restored_sum - s) >> 1)
    return [_to_int16_array(left), _to_int16_array(right)]


def _read_rice_residual(br, rice_parameter):
    """Read one Rice-coded folded residual (zero-unary then remainder)."""
    quotient = 0
    while br.read_bit() == 0:
        quotient += 1
        if quotient > (1 << 30):
            raise _DecodeError("Rice unary quotient implausibly large")
    remainder = br.read(rice_parameter) if rice_parameter else 0
    folded = (quotient << rice_parameter) | remainder
    if folded & 1:
        return -(folded >> 1) - 1
    return folded >> 1


def _decode_residuals(br, block_size, predictor_order):
    method = br.read(2)
    if method not in (0, 1):
        raise _DecodeError("reserved residual coding method %d" % method)
    partition_order = br.read(4)
    partitions = 1 << partition_order
    if block_size % partitions != 0:
        raise _DecodeError(
            "partition order %d does not divide block size %d"
            % (partition_order, block_size))
    partition_samples = block_size >> partition_order
    if partition_samples <= predictor_order:
        raise _DecodeError(
            "partition has %d samples but predictor order is %d"
            % (partition_samples, predictor_order))

    param_bits = 4 if method == 0 else 5
    escape_code = (1 << param_bits) - 1
    residuals = []

    for partition in range(partitions):
        # The first partition loses the predictor warm-up samples.
        count = (partition_samples - predictor_order
                 if partition == 0 else partition_samples)
        rice_param = br.read(param_bits)

        if rice_param == escape_code:
            escape_bits = br.read(5)
            if escape_bits == 0:
                residuals.extend([0] * count)
            else:
                for _ in range(count):
                    residuals.append(br.read_signed(escape_bits))
        else:
            for _ in range(count):
                residuals.append(_read_rice_residual(br, rice_param))

    expected = block_size - predictor_order
    if len(residuals) != expected:
        raise _DecodeError(
            "decoded %d residual samples, expected %d"
            % (len(residuals), expected))
    return residuals


def _apply_wasted(samples, wasted):
    if wasted:
        return [s << wasted for s in samples]
    return samples


def _decode_subframe(br, block_size, frame_bps, extra_bits=0):
    """Decode one subframe and return its reconstructed samples as ints.

    ``frame_bps`` is the frame's coded bit depth (16 for the supported
    input); ``extra_bits`` is 1 for a stereo side subframe.  Wasted bits are
    handled inside and the returned values already have the wasted zero LSBs
    restored.
    """
    header = br.read(8)
    if (header >> 7) & 1:
        raise _DecodeError("subframe padding bit is set")
    subframe_type = (header >> 1) & 0x3F
    wasted_flag = header & 1

    wasted = 0
    if wasted_flag:
        # k-1 is encoded as zero-unary; e.g. k=3 -> bits 0b001.
        unary = 0
        while br.read_bit() == 0:
            unary += 1
            if unary > 31:
                raise _DecodeError("wasted-bits unary too long")
        wasted = unary + 1

    sub_bps = frame_bps + extra_bits - wasted
    if sub_bps <= 0 or sub_bps > 32:
        raise _DecodeError("invalid wasted bits count %d (frame bps %d)"
                           % (wasted, frame_bps))

    if subframe_type == 0:
        # CONSTANT: one signed sample repeated for the whole block.
        value = br.read_signed(sub_bps)
        value <<= wasted
        return [value] * block_size

    if subframe_type == 1:
        # VERBATIM: block_size raw big-endian signed samples.
        samples = [br.read_signed(sub_bps) for _ in range(block_size)]
        return _apply_wasted(samples, wasted)

    if 8 <= subframe_type <= 12:
        order = subframe_type - 8
        warmup = [br.read_signed(sub_bps) for _ in range(order)]
        residuals = _decode_residuals(br, block_size, order)
        reconstructed = list(warmup)
        for residual in residuals:
            if order == 0:
                prediction = 0
            elif order == 1:
                prediction = reconstructed[-1]
            elif order == 2:
                prediction = 2 * reconstructed[-1] - reconstructed[-2]
            elif order == 3:
                prediction = (3 * reconstructed[-1] - 3 * reconstructed[-2]
                              + reconstructed[-3])
            else:
                prediction = (4 * reconstructed[-1]
                              - 6 * reconstructed[-2]
                              + 4 * reconstructed[-3]
                              - reconstructed[-4])
            reconstructed.append(prediction + residual)
        if len(reconstructed) != block_size:
            raise _DecodeError("fixed subframe produced %d samples, expected %d"
                               % (len(reconstructed), block_size))
        return _apply_wasted(reconstructed, wasted)

    if 32 <= subframe_type <= 63:
        order = subframe_type - 31
        warmup = [br.read_signed(sub_bps) for _ in range(order)]

        precision_field = br.read(4)
        if precision_field == 0x0F:
            raise _DecodeError("invalid LPC coefficient precision field 15")
        coefficient_precision = precision_field + 1
        shift = br.read_signed(5)
        if shift < 0:
            raise _DecodeError("negative LPC shift %d" % shift)
        coefficients = [br.read_signed(coefficient_precision)
                        for _ in range(order)]

        residuals = _decode_residuals(br, block_size, order)
        reconstructed = list(warmup)
        for residual in residuals:
            idx = len(reconstructed)
            acc = 0
            for i in range(order):
                acc += coefficients[i] * reconstructed[idx - 1 - i]
            prediction = acc >> shift  # arithmetic shift on Python ints
            reconstructed.append(prediction + residual)
        if len(reconstructed) != block_size:
            raise _DecodeError("LPC subframe produced %d samples, expected %d"
                               % (len(reconstructed), block_size))
        return _apply_wasted(reconstructed, wasted)

    raise _DecodeError("illegal/reserved subframe type code %d" % subframe_type)


class FrameReport:
    __slots__ = ("offset", "end_offset", "sample_start", "block_size",
                 "ok", "reason", "crc8_ok", "crc16_ok", "channels")

    def __init__(self, **kwargs):
        for slot in self.__slots__:
            setattr(self, slot, kwargs.get(slot))

    def as_dict(self):
        return {slot: getattr(self, slot) for slot in self.__slots__}


class GoodFrame:
    __slots__ = ("start", "end", "sample_start", "block_size", "channels",
                 "pcm", "crc16_ok")

    def __init__(self, start, end, header, pcm, crc16_ok):
        self.start = start
        self.end = end
        self.sample_start = header.sample_start
        self.block_size = header.block_size
        self.channels = header.channels
        self.pcm = pcm  # list[array('h')], one per channel
        self.crc16_ok = crc16_ok

    @property
    def sample_end(self):
        return self.sample_start + self.block_size


class Diagnostic:
    __slots__ = ("offset", "end_offset", "sample_start", "sample_end",
                 "reason", "kind")

    def __init__(self, offset, reason, kind="bad_frame", end_offset=None,
                 sample_start=None, sample_end=None):
        self.offset = offset
        self.end_offset = end_offset if end_offset is not None else offset + 1
        self.reason = reason
        self.kind = kind
        self.sample_start = sample_start
        self.sample_end = sample_end

    def as_dict(self):
        return {"offset": self.offset, "end_offset": self.end_offset,
                "sample_start": self.sample_start, "sample_end": self.sample_end,
                "kind": self.kind, "reason": self.reason}


class Gap:
    __slots__ = ("byte_start", "byte_end", "sample_start", "sample_end",
                 "events")

    def __init__(self, byte_start, byte_end, sample_start, sample_end, events=None):
        self.byte_start = byte_start
        self.byte_end = byte_end
        self.sample_start = sample_start
        self.sample_end = sample_end
        self.events = events or []

    def as_dict(self):
        return {"byte_range": (self.byte_start, self.byte_end),
                "sample_range": (self.sample_start, self.sample_end),
                "events": [e.as_dict() for e in self.events]}


def _find_sync(data, pos, end):
    """Find the next ``FF F8``/``FF F9`` sync pair at or after ``pos``."""
    i = pos
    while i + 1 < end:
        if data[i] == 0xFF and data[i + 1] in (0xF8, 0xF9):
            return i
        i += 1
    return None


def scan_frames(data, meta):
    """Walk the audio region and verify every frame.

    Returns ``(good_frames, diagnostics, gaps)``.  The walker never trusts a
    declared frame length of an unverified frame: on any failure it advances
    one byte and re-synchronises, so a false sync marker inside a damaged
    region cannot hide or shift later valid audio.
    """
    audio_start = meta.audio_start
    file_end = len(data)
    good = []
    diagnostics = []
    pos = audio_start

    while pos < file_end:
        sync = _find_sync(data, pos, file_end)
        if sync is None:
            if pos < file_end:
                diagnostics.append(Diagnostic(
                    pos, "末尾/残余字节中找不到任何帧同步标记 / no frame "
                         "sync in trailing bytes",
                    kind="trailing_bytes", end_offset=file_end))
            break
        if sync > pos:
            diagnostics.append(Diagnostic(
                pos, "帧之间存在无法解析的字节间隙 / unparsed byte gap "
                     "before resync",
                kind="byte_gap", end_offset=sync))

        try:
            header = parse_frame_header(data, sync, file_end, meta)
        except _HeaderError as exc:
            diagnostics.append(Diagnostic(
                sync, "帧头无效或 CRC-8 失败 / invalid frame header: %s" % exc,
                kind="bad_header", end_offset=min(sync + 2, file_end)))
            pos = sync + 1
            continue

        if not header.crc8_ok:
            diagnostics.append(Diagnostic(
                sync,
                "帧头 CRC-8 校验错误（存储 0x%02x，计算 0x%02x）/ header "
                "CRC-8 mismatch" % (header.crc8_stored, header.crc8_calc),
                kind="crc8_error", end_offset=header.end,
                sample_start=header.sample_start,
                sample_end=header.sample_start + header.block_size))
            pos = sync + 1
            continue

        # Header is plausible and CRC-8 valid: decode the body and check
        # CRC-16.  Any failure rejects this frame and triggers bytewise
        # resynchronisation.
        try:
            br = BitReader(data, header.body_start, file_end)
            mode = header.decorrelation
            if mode == "right_side":
                # Wire order is side (extra bit), then right.
                wire_spec = ((1, 1), (0, 2))
            elif mode in ("left_side", "mid_side"):
                # Wire order is left/mid (normal depth), then side (extra).
                wire_spec = ((0, 1), (1, 2))
            else:
                wire_spec = tuple((0, 1) for _ in range(header.channels))

            raw_subframes = []
            for extra_bits, _channel in wire_spec:
                raw_subframes.append(_decode_subframe(
                    br, header.block_size, header.bits_per_sample,
                    extra_bits=extra_bits))
            br.align_to_byte()
            crc_pos = br.pos
            if crc_pos + 2 > file_end:
                raise _DecodeError("truncated frame footer (CRC-16)")
            stored_crc = struct.unpack(">H", data[crc_pos:crc_pos + 2])[0]
            calculated_crc = crc16(data[sync:crc_pos])
            if stored_crc != calculated_crc:
                raise _DecodeError(
                    "CRC-16 校验错误（存储 0x%04x，计算 0x%04x）/ frame "
                    "CRC-16 mismatch" % (stored_crc, calculated_crc))
            for subframe_samples in raw_subframes:
                if len(subframe_samples) != header.block_size:
                    raise _DecodeError(
                        "decoded subframe has %d samples, header declares %d"
                        % (len(subframe_samples), header.block_size))
            pcm = _decorrelate(header, raw_subframes)
        except (_DecodeError, IndexError, struct.error, OverflowError) as exc:
            diagnostics.append(Diagnostic(
                sync, "帧无法核验：%s / frame unverifiable: %s" % (exc, exc),
                kind="frame_error", end_offset=min(file_end, sync + 2),
                sample_start=header.sample_start,
                sample_end=header.sample_start + header.block_size))
            pos = sync + 1
            continue

        frame_end = crc_pos + 2
        good.append(GoodFrame(sync, frame_end, header, pcm, True))
        pos = frame_end

    gaps = _build_gaps(data, meta, good, diagnostics)
    return good, diagnostics, gaps


def _build_gaps(data, meta, good, diagnostics):
    """Construct byte/sample gap records between verified frames."""
    file_end = len(data)
    ordered = sorted(good, key=lambda f: f.start)
    gaps = []

    prev_byte_end = meta.audio_start
    prev_sample_end = 0
    for frame in ordered:
        if frame.start > prev_byte_end:
            gaps.append(Gap(prev_byte_end, frame.start,
                            prev_sample_end, frame.sample_start))
        prev_byte_end = frame.end
        prev_sample_end = frame.sample_end
    if prev_byte_end < file_end:
        gaps.append(Gap(prev_byte_end, file_end,
                        prev_sample_end, meta.total_samples))

    # Attach diagnostic events to the gap that contains their offset.
    for event in diagnostics:
        for gap in gaps:
            if gap.byte_start <= event.offset < gap.byte_end:
                gap.events.append(event)
                break
        else:
            # Event outside every gap (e.g. inside a rejected candidate whose
            # range is only a couple of bytes): keep a singleton gap.
            gaps.append(Gap(event.offset, max(event.end_offset, event.offset + 1),
                            event.sample_start if event.sample_start is not None else 0,
                            (event.sample_end if event.sample_end is not None
                             else (event.sample_start or 0) + 1),
                            [event]))

    gaps.sort(key=lambda g: g.byte_start)
    return gaps


def analyze_flac(source):
    """Parse and verify a FLAC without writing anything.

    Returns a dict with the stream metadata and per-frame reports plus the
    unverifiable gaps.  This is primarily a diagnostic entry point.
    """
    path = os.fspath(source)
    with open(path, "rb") as handle:
        data = handle.read()
    meta = parse_metadata(data)
    good, diagnostics, gaps = scan_frames(data, meta)
    covered = [(f.sample_start, f.sample_end) for f in good]
    unverified = complement_ranges(covered, meta.total_samples)
    return {
        "path": os.path.abspath(path),
        "sample_rate": meta.sample_rate,
        "channels": meta.channels,
        "bits_per_sample": meta.bits_per_sample,
        "total_samples": meta.total_samples,
        "frames_verified": len(good),
        "diagnostics": [d.as_dict() for d in diagnostics],
        "gaps": [g.as_dict() for g in gaps],
        "unverified_sample_ranges": unverified,
        "frame_reports": [
            FrameReport(offset=f.start, end_offset=f.end,
                        sample_start=f.sample_start, block_size=f.block_size,
                        ok=True, reason=None, crc8_ok=True, crc16_ok=True,
                        channels=f.channels).as_dict()
            for f in sorted(good, key=lambda f: f.start)
        ],
    }


# ---------------------------------------------------------------------------
# Output encoding (standard FLAC with verbatim subframes)
# ---------------------------------------------------------------------------


def _block_size_code(block_size):
    if block_size == 192:
        return 1, None
    if block_size == 576:
        return 2, None
    if block_size == 1152:
        return 3, None
    if block_size == 2304:
        return 4, None
    if block_size == 4608:
        return 5, None
    if 256 <= block_size <= 32768 and (block_size & (block_size - 1)) == 0:
        return block_size.bit_length() - 1, None
    if block_size <= 256:
        return 6, "u8"
    return 7, "u16"


def _encode_output_frame(frame_index, sample_start, block_size, sample_rate,
                         channels, channel_data, md5):
    """Encode one fixed-blocking frame with verbatim 16-bit subframes."""
    header = bytearray(b"\xff\xf8")  # sync + reserved 0 + fixed strategy
    block_code, extra_kind = _block_size_code(block_size)
    rate_code = 0  # sample rate is taken from STREAMINFO
    header.append((block_code << 4) | rate_code)
    channel_code = 0 if channels == 1 else 1
    bps_code = 4  # 16 bits per sample
    header.append((channel_code << 4) | (bps_code << 1))  # reserved bit 0
    header += encode_coded_number(frame_index)
    if extra_kind == "u8":
        header.append(block_size - 1)
    elif extra_kind == "u16":
        header += struct.pack(">H", block_size - 1)
    header.append(crc8(bytes(header)))

    frame = bytearray(header)

    # MD5 is defined over interleaved signed 16-bit little-endian PCM.
    if channels == 1:
        segment = channel_data[0][sample_start:sample_start + block_size]
        md5.update(struct.pack("<%dh" % block_size, *segment))
        frame.append(0x02)  # subframe header: padding 0, type VERBATIM(1), wasted 0
        frame += struct.pack(">%dh" % block_size, *segment)
    else:
        left = channel_data[0][sample_start:sample_start + block_size]
        right = channel_data[1][sample_start:sample_start + block_size]
        interleaved = [0] * (block_size * 2)
        interleaved[0::2] = left
        interleaved[1::2] = right
        md5.update(struct.pack("<%dh" % (block_size * 2), *interleaved))
        frame.append(0x02)
        frame += struct.pack(">%dh" % block_size, *left)
        frame.append(0x02)
        frame += struct.pack(">%dh" % block_size, *right)

    frame += struct.pack(">H", crc16(bytes(frame)))
    return bytes(frame)


def _build_output_flac(source_data, meta, channels_pcm):
    """Build the complete output FLAC bytes.

    The original metadata region (including STREAMINFO and any tags/pictures)
    is copied verbatim; only the STREAMINFO block-size hint and MD5 signature
    are refreshed to describe the delivered audio.
    """
    total = meta.total_samples
    if total <= 4096:
        frame_block = total
    else:
        frame_block = 4096

    md5 = hashlib.md5()
    frames = []
    frame_index = 0
    for sample_start in range(0, total, frame_block):
        block_size = min(frame_block, total - sample_start)
        frames.append(_encode_output_frame(
            frame_index, sample_start, block_size, meta.sample_rate,
            meta.channels, channels_pcm, md5))
        frame_index += 1

    audio_bytes = b"".join(frames)

    # Patch the copied metadata region (the FLAC metadata blocks right after
    # the fLaC signature; a leading ID3v2 tag, if any, is not carried into the
    # clean native FLAC deliverable).
    flac_base = meta.flac_base or 0
    region = bytearray(source_data[flac_base + 4:meta.audio_start])
    # STREAMINFO payload begins at region offset 4 (the 4-byte block header
    # starts at the first byte of the region).
    si_payload = 4
    last_block = total % frame_block
    min_block = last_block if (last_block and last_block < frame_block) else frame_block
    max_block = frame_block
    struct.pack_into(">HH", region, si_payload + 0, min_block, max_block)
    # Packed sample-rate/channels/bits/total fields (payload bytes 10..17)
    # are unchanged because all delivery parameters are identical.
    region[si_payload + 18:si_payload + 34] = md5.digest()

    return b"fLaC" + bytes(region) + audio_bytes, md5.hexdigest()


def _atomic_write(target_path, payload):
    target_abs = os.path.abspath(os.fspath(target_path))
    target_dir = os.path.dirname(target_abs) or "."
    fd, tmp_path = tempfile.mkstemp(
        prefix=".flac-redact-", suffix=".tmp", dir=target_dir)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_abs)
        try:
            dir_fd = os.open(target_dir, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            # Directory fsync is a durability nicety; the atomic replace is
            # already the correctness guarantee.
            pass
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return target_abs


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------


class RedactionResult:
    """Information about a successful publication."""

    __slots__ = ("target", "source", "sample_rate", "channels",
                 "bits_per_sample", "total_samples", "muted_intervals",
                 "frames_verified", "bytes_written", "md5",
                 "tolerated_unverified_ranges", "warnings")

    def __init__(self, **kwargs):
        for slot in self.__slots__:
            setattr(self, slot, kwargs.get(slot))

    def __repr__(self):
        return ("RedactionResult(target=%r, sr=%d, ch=%d, total=%d, "
                "muted=%r, frames=%d)" % (
                    self.target, self.sample_rate, self.channels,
                    self.total_samples, self.muted_intervals,
                    self.frames_verified))

    def __fspath__(self):
        # The result doubles as the published destination path, so callers
        # can pass the return value directly to open()/soundfile/etc.
        return self.target

    def __str__(self):
        return self.target

    def as_dict(self):
        return {slot: getattr(self, slot) for slot in self.__slots__}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def mute_sample_intervals(source, target, intervals=None, *,
                          ranges=None, mute_ranges=None):
    """Mute the given half-open sample intervals in a native FLAC copy.

    Parameters
    ----------
    source:
        Path to the input native FLAC (16-bit mono/stereo, intact
        STREAMINFO with a non-zero total sample count).
    target:
        Path of the deliverable FLAC.  The file is published atomically; on
        failure any pre-existing target is left untouched and a missing
        target is never created.  Must differ from ``source`` so the original
        recording is preserved.
    intervals:
        Iterable of ``(start, end)`` integer pairs with zero-based sample
        positions and half-open semantics (start inclusive, end exclusive).
        Intervals may overlap or touch and may lie inside a single frame.
        Every channel's samples in those ranges become exactly zero.
        The same value may be supplied via the ``ranges`` or ``mute_ranges``
        keyword.

    Returns
    -------
    RedactionResult

    Raises
    ------
    ValueError
        Invalid interval arguments or source/target being the same path.
    InvalidFlacError
        Source is not a supported native FLAC.
    UnverifiableSamplesError
        Samples outside the mute coverage cannot be verified (frame CRC
        errors, illegal subframes, truncation, ...).  ``sample_ranges`` and
        ``byte_ranges`` identify what could not be preserved.
    OSError / PublishError
        Filesystem problems while reading the source or publishing target.
    """
    if intervals is None:
        intervals = ranges if ranges is not None else mute_ranges
    if intervals is None:
        raise ValueError("intervals (or ranges/mute_ranges) is required")

    source_path = os.fspath(source)
    target_path = os.fspath(target)

    with open(source_path, "rb") as handle:
        data = handle.read()

    meta = parse_metadata(data)
    muted = normalize_intervals(intervals, meta.total_samples)

    source_abs = os.path.abspath(source_path)
    target_abs = os.path.abspath(target_path)
    if source_abs == target_abs:
        raise ValueError(
            "目标路径不能与源录音相同 / target must differ from source so "
            "the original recording is preserved: %s" % source_abs)
    if os.path.exists(target_abs) and os.path.exists(source_abs):
        try:
            if os.path.samefile(source_abs, target_abs):
                raise ValueError(
                    "目标路径与源录音指向同一个文件（硬链接/符号链接）/ "
                    "target is the same file as source: %s" % target_abs)
        except OSError:
            pass

    good, diagnostics, gaps = scan_frames(data, meta)

    covered = [(frame.sample_start, frame.sample_end) for frame in good]
    unverified = complement_ranges(covered, meta.total_samples)
    required = subtract_coverage(unverified, muted)

    if required:
        blocking_gaps = []
        reported_byte_ranges = []
        for gap in gaps:
            if gap.sample_end <= gap.sample_start:
                continue
            if any(not (req_end <= gap.sample_start or req_start >= gap.sample_end)
                   for req_start, req_end in required):
                blocking_gaps.append(gap)
                reported_byte_ranges.append((gap.byte_start, gap.byte_end))
        # Also surface every exact rejected-frame offset as byte positions.
        detail_records = [d.as_dict() for d in diagnostics]
        for event in diagnostics:
            if event.kind in ("bad_frame", "frame_error", "crc8_error",
                              "bad_header"):
                reported_byte_ranges.append(
                    (event.offset, max(event.end_offset, event.offset + 1)))
        reported_byte_ranges = merge_ranges(reported_byte_ranges)

        reason_lines = []
        for diag in diagnostics:
            reason_lines.append("  - byte offset %d%s: %s" % (
                diag.offset,
                (" samples [%s, %s)" % (diag.sample_start, diag.sample_end))
                if diag.sample_start is not None else "",
                diag.reason))
        message = (
            "拒绝发布消音副本：有 %d 段需要保留的样本无法核验（不能保留的样本"
            "区间 %s），受影响的文件字节位置 %s。\n"
            "Refusing to publish: unverifiable samples outside the mute "
            "ranges; non-preservable sample intervals=%s; affected file byte "
            "ranges=%s.\n损坏/重同步详情:\n%s"
            % (len(required), required, reported_byte_ranges,
               required, reported_byte_ranges,
               "\n".join(reason_lines) if reason_lines else "  (no frame "
               "diagnostics)"))
        raise UnverifiableSamplesError(
            message,
            byte_ranges=reported_byte_ranges,
            sample_ranges=required,
            details=detail_records)

    # All unverifiable samples are covered by mute: build the full-duration
    # PCM image.  Verified frames are placed at their declared sample
    # positions; every other position stays zero (and is then muted anyway).
    channels_pcm = [array("h", [0]) * meta.total_samples
                    for _ in range(meta.channels)]
    for frame in good:
        for channel in range(meta.channels):
            segment = frame.pcm[channel]
            start = frame.sample_start
            end = start + len(segment)
            if start < 0 or end > meta.total_samples:
                raise InvalidFlacError(
                    "已核验帧的样本区间 [%d, %d) 超出声明总样本数 %d "
                    "/ verified frame out of declared range"
                    % (start, end, meta.total_samples),
                    byte_ranges=[(frame.start, frame.end)],
                    sample_ranges=[(max(0, start), min(end, meta.total_samples))])
            channels_pcm[channel][start:end] = segment

    zero_segment_cache = {}
    for start, end in muted:
        length = end - start
        zeros = zero_segment_cache.get(length)
        if zeros is None:
            zeros = array("h", [0]) * length
            zero_segment_cache[length] = zeros
        for channel in range(meta.channels):
            channels_pcm[channel][start:end] = zeros

    payload, md5_hex = _build_output_flac(data, meta, channels_pcm)

    try:
        target_abs = _atomic_write(target_abs, payload)
    except OSError as exc:
        raise PublishError(
            "无法写入目标文件 / failed to publish target %s: %s"
            % (target_abs, exc)) from exc

    warnings = []
    if unverified:
        warnings.append(
            "全部无法核验样本均位于消音区间内，已按静音交付完整时长副本；"
            "unverifiable ranges tolerated because covered by mute: %s"
            % unverified)

    return RedactionResult(
        target=target_abs,
        source=source_abs,
        sample_rate=meta.sample_rate,
        channels=meta.channels,
        bits_per_sample=16,
        total_samples=meta.total_samples,
        muted_intervals=muted,
        frames_verified=len(good),
        bytes_written=len(payload),
        md5=md5_hex,
        tolerated_unverified_ranges=unverified,
        warnings=warnings)


# Descriptive aliases.
redact_flac = mute_sample_intervals
redact = mute_sample_intervals
mute_flac = mute_sample_intervals
silence_sample_intervals = mute_sample_intervals
apply_mute_intervals = mute_sample_intervals
mute_ranges = mute_sample_intervals


class FlacRedactor:
    """Small stateless facade around :func:`mute_sample_intervals`.

    The instance carries no per-recording state, so one ``FlacRedactor`` may
    be reused for any number of recordings in the same process.
    """

    def mute(self, source, target, intervals=None, **kwargs):
        return mute_sample_intervals(source, target, intervals, **kwargs)

    def redact(self, source, target, intervals=None, **kwargs):
        return mute_sample_intervals(source, target, intervals, **kwargs)

    def analyze(self, source):
        return analyze_flac(source)


# Exception name aliases for callers that prefer domain-specific names.
RedactionError = FlacRedactionError
FlacMuteError = FlacRedactionError
FlacVerificationError = UnverifiableSamplesError
UnverifiableAudioError = UnverifiableSamplesError
CorruptFrameError = UnverifiableSamplesError
FlacFormatError = InvalidFlacError


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------


def _parse_cli_interval(text):
    for sep in (":", ",", "-"):
        if sep in text:
            left, right = text.split(sep, 1)
            # A negative endpoint would start with '-'; only use '-' separator
            # when the left side is non-negative and the split is sane.
            if sep == "-" and left.lstrip().startswith("-"):
                continue
            return int(left), int(right)
    raise ValueError("cannot parse interval %r (expected START:END)" % text)


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="flac_redaction",
        description="Mute sample intervals in a native 16-bit FLAC and "
                    "publish a verifiable standard FLAC copy.")
    parser.add_argument("source", help="input native FLAC path")
    parser.add_argument("target", help="output FLAC path")
    parser.add_argument("-i", "--interval", dest="intervals",
                        action="append", default=[],
                        help="half-open sample interval START:END "
                             "(repeatable; overlaps allowed)")
    parser.add_argument("--json", action="store_true",
                        help="print a JSON result/report")
    args = parser.parse_args(argv)

    intervals = [_parse_cli_interval(item) for item in args.intervals]
    if not intervals:
        parser.error("at least one --interval START:END is required")

    try:
        result = mute_sample_intervals(args.source, args.target, intervals)
    except UnverifiableSamplesError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": "UnverifiableSamplesError",
                              "message": str(exc),
                              "byte_ranges": exc.byte_ranges,
                              "sample_ranges": exc.sample_ranges,
                              "details": exc.details}, ensure_ascii=False,
                              indent=2))
        else:
            print(str(exc), file=__import__("sys").stderr)
        return 3
    except FlacRedactionError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": type(exc).__name__,
                              "message": str(exc),
                              "byte_ranges": exc.byte_ranges,
                              "sample_ranges": exc.sample_ranges},
                             ensure_ascii=False, indent=2))
        else:
            print("error: %s" % exc, file=__import__("sys").stderr)
        return 1
    except (ValueError, OSError) as exc:
        print("error: %s" % exc, file=__import__("sys").stderr)
        return 2

    if args.json:
        print(json.dumps({"ok": True, **result.as_dict()},
                          ensure_ascii=False, indent=2))
    else:
        print("published %s (%d Hz, %d ch, %d samples, %d bytes, %d frames "
              "verified)" % (result.target, result.sample_rate,
                             result.channels, result.total_samples,
                             result.bytes_written, result.frames_verified))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

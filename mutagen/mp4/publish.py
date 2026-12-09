# Copyright (C) 2026 The Mutagen Authors
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

"""Streaming "fast-start" publishing for non-fragmented MP4/M4A files.

The entry point :func:`publish` turns a recorded MP4 whose playback index
(``moov``) may be located after the media data (``mdat``) into a plain,
streaming-friendly MP4 in which the complete index is written before the
first media data.

The transformation is intentionally byte-oriented and streaming:

* top-level boxes are copied in a reordered sequence
  (prefix boxes, rewritten ``moov``, then all ``mdat``/remaining boxes);
* encoded sample data (``mdat`` payloads) is copied verbatim;
* only the chunk-offset tables (``stco``/``co64``) are patched so they
  point at the new locations of the media blocks, and a ``stco`` table is
  promoted to ``co64`` when the new offsets no longer fit 32 bits;
* every containing box size that changes because of such a promotion is
  updated;
* all other index boxes (timeline tables, sample sizes, sample-to-chunk
  maps, tags and chapters) are copied unchanged.

All parsing and copying happens in bounded-size buffers; tables with tens
of millions of entries are never materialised as Python lists.  The
function is stateless apart from its arguments and can be called any number
of times in the same Python process.

On any structural or index-validation error :class:`PublishError` is
raised with a location pointing at the offending atom (path and original
file offset) and/or track.  The destination is only replaced atomically
after the whole file has been validated and written to a temporary file, so
a failed call never leaves a partial publish and never overwrites an
existing destination.
"""

from __future__ import annotations

import bisect
import os
import stat
import struct
import sys
import tempfile
from array import array
from collections import namedtuple

from . import error as _MP4Error

__all__ = [
    "PublishError",
    "publish",
    "publish_file",
    "publish_mp4",
    "publish_faststart",
    "faststart",
]

U32_MAX = 0xFFFFFFFF

#: Size of the copy buffers and table entry batches.
BUFFER_SIZE = 1 << 20
BATCH_ENTRIES = 8192

# Atom types that may contain further atoms on the path to the sample
# tables (plus a few other common containers that are structurally checked).
_CONTAINER_BOXES = frozenset([
    b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"meta",
    b"ilst", b"edts", b"dinf", b"dref", b"tref", b"mvex", b"meco",
    b"sinf", b"schi", b"moof", b"traf",
])

# Full-box containers whose version/flags (and, for dref, entry count)
# precede the first child atom.
_FULL_CONTAINER_SKIP = {
    b"meta": 4,
    b"dref": 8,
}

_OFFSET_TABLES = (b"stco", b"co64")

Box = namedtuple("Box", ["name", "offset", "hdr_len", "size", "end",
                          "path", "label"])


class PublishError(_MP4Error):
    """Raised when an MP4 cannot be safely published.

    Attributes:
        atom_path: human readable atom path inside the original file,
            e.g. ``moov/trak[1]/mdia/minf/stbl/stco``
        offset: byte offset of the offending atom or value in the
            original source file
        track: 1-based track ordinal (with track ID when known) involved
            in the failure
    """

    def __init__(self, message, atom_path=None, offset=None, track=None):
        self.atom_path = atom_path
        self.offset = offset
        self.track = track
        location = []
        if track is not None:
            location.append("track=%s" % track)
        if atom_path:
            location.append("atom=%s" % atom_path)
        if offset is not None:
            location.append("offset=%d (0x%x)" % (offset, offset))
        if location:
            message = "%s [%s]" % (message, ", ".join(location))
        super(PublishError, self).__init__(message)


# ---------------------------------------------------------------------------
# Low level helpers
# ---------------------------------------------------------------------------

def _read_exact(f, count, label):
    """Read exactly *count* bytes, raising PublishError on short reads."""
    parts = []
    remaining = count
    while remaining > 0:
        chunk = f.read(remaining)
        if not chunk:
            raise PublishError("unexpected end of file while reading %s"
                                % label, atom_path=label)
        parts.append(chunk)
        remaining -= len(chunk)
    return parts[0] if len(parts) == 1 else b"".join(parts)


def _parse_header_bytes(raw8, ext, pos, parent_end, label):
    """Parse an 8-byte header (plus optional 8-byte largesize)."""
    size32, name = struct.unpack(">I4s", raw8)
    hdr_len = 8
    if size32 == 1:
        if ext is None or len(ext) < 8:
            raise PublishError("truncated 64-bit box header",
                                atom_path=label, offset=pos)
        size = struct.unpack(">Q", ext)[0]
        hdr_len = 16
        if size < 16:
            raise PublishError("invalid 64-bit box size %d for %r"
                                % (size, name.decode("latin1")),
                                atom_path=label, offset=pos)
    elif size32 == 0:
        size = parent_end - pos
        if size < 8:
            raise PublishError("zero-length box %r has no room"
                                % name.decode("latin1"),
                                atom_path=label, offset=pos)
    else:
        if size32 < 8:
            raise PublishError("invalid box size %d (< 8) for %r"
                                % (size32, name.decode("latin1")),
                                atom_path=label, offset=pos)
        size = size32

    end = pos + size
    if end > parent_end:
        raise PublishError(
            "box %r at offset %d declares size %d, ending at %d beyond "
            "the enclosing boundary %d"
            % (name.decode("latin1"), pos, size, end, parent_end),
            atom_path=label, offset=pos)
    return name, hdr_len, size, end


def _read_box_header_at(f, pos, parent_end, label):
    """Seek to *pos* and read/validate a box header."""
    f.seek(pos)
    raw = f.read(8)
    if len(raw) < 8:
        raise PublishError("truncated box header", atom_path=label,
                            offset=pos)
    size32, _name = struct.unpack(">I4s", raw)
    ext = f.read(8) if size32 == 1 else None
    if size32 == 1 and (ext is None or len(ext) < 8):
        raise PublishError("truncated 64-bit box header",
                            atom_path=label, offset=pos)
    name, hdr_len, size, end = _parse_header_bytes(
        raw, ext, pos, parent_end, label)
    return Box(name, pos, hdr_len, size, end, (), label)


def _render_header(name, size, old_hdr_len):
    """Render a box header for *name* with the given total *size*."""
    if size <= U32_MAX and old_hdr_len == 8:
        return struct.pack(">I4s", size, name)
    return struct.pack(">I4sQ", 1, name, size)


def _iter_u32(f, start, count, label):
    """Yield *count* big-endian uint32 values from a table entry array."""
    f.seek(start)
    remaining = count
    while remaining > 0:
        n = min(BATCH_ENTRIES, remaining)
        raw = _read_exact(f, 4 * n, label)
        for value in struct.unpack(">%dI" % n, raw):
            yield value
        remaining -= n


def _iter_u64(f, start, count, label):
    """Yield *count* big-endian uint64 values from a table entry array."""
    f.seek(start)
    remaining = count
    while remaining > 0:
        n = min(BATCH_ENTRIES, remaining)
        raw = _read_exact(f, 8 * n, label)
        for value in struct.unpack(">%dQ" % n, raw):
            yield value
        remaining -= n


def _iter_records(f, start, count, fmt, rec_size, label):
    """Yield fixed-width records packed with *fmt* in bounded batches."""
    f.seek(start)
    remaining = count
    while remaining > 0:
        n = min(BATCH_ENTRIES, remaining)
        raw = _read_exact(f, rec_size * n, label)
        for record in struct.iter_unpack(fmt, raw):
            yield record
        remaining -= n


# ---------------------------------------------------------------------------
# Layout inspection
# ---------------------------------------------------------------------------

class TrackInfo(object):
    __slots__ = ("no", "track_id", "trak", "label", "tables",
                 "offset_box", "size_box", "stsc_box")

    def __init__(self, no, trak, label):
        self.no = no
        self.track_id = None
        self.trak = trak
        self.label = label
        self.tables = {}
        self.offset_box = None
        self.size_box = None
        self.stsc_box = None

    def desc(self):
        if self.track_id is not None:
            return "%d (track_ID=%d)" % (self.no, self.track_id)
        return str(self.no)


class MdatInfo(object):
    __slots__ = ("box", "start", "end", "top_index", "d", "label")

    def __init__(self, box, top_index, moov_index, moov_size):
        self.box = box
        self.start = box.offset + box.hdr_len
        self.end = box.end
        self.top_index = top_index
        # New moov is inserted right before the first mdat while the old
        # moov is removed from its original slot.  An mdat after the old
        # moov shifts by S - moov_size; one before it shifts by S.
        self.d = -moov_size if top_index > moov_index else 0
        self.label = "mdat@%d" % box.offset


class Layout(object):
    def __init__(self, file_size, top_boxes, moov, moov_index, mdats):
        self.file_size = file_size
        self.top_boxes = top_boxes
        self.moov = moov
        self.moov_index = moov_index
        self.mdats = mdats
        self.tracks = []
        #: all stco/co64 boxes inside moov, in document order
        self.offset_boxes = []
        #: Box offset -> TrackInfo (may be None for non-track tables)
        self.track_by_offset = {}
        #: Box offset -> list of ancestor Box offsets (moov .. stbl)
        self.chain_by_offset = {}
        #: Box offset -> Box reference for every box inside moov
        self.refs = {}
        #: Box offset -> parent box offset inside the moov tree
        self.parent = {}
        #: Box offset -> OffsetPlan
        self.plans = {}

        # Compact mdat containment lookup arrays (payload starts sorted).
        self.mdat_starts = array("Q", (m.start for m in mdats))
        self.mdat_ends = array("Q", (m.end for m in mdats))
        #: per-mdat relocation constant d_m; patched delta == S + d_m
        self.mdat_d = array("q", (m.d for m in mdats))

        # Filled by resolve_layout:
        self.prefix = []
        self.suffix = []
        self.walk = set()
        self.convert = set()
        self.delta = {}
        self.S = moov.size

    def find_mdat(self, pos):
        """Return index of the mdat payload range containing *pos*."""
        i = bisect.bisect_right(self.mdat_starts, pos) - 1
        if i < 0 or pos >= self.mdat_ends[i]:
            return -1
        return i


class OffsetPlan(object):
    __slots__ = ("box", "count", "width", "max_shifted_base")

    def __init__(self, box, count, width, max_shifted_base):
        self.box = box
        self.count = count
        self.width = width  # 4 for stco, 8 for co64
        #: max(old_offset + d_mdat) over all entries
        self.max_shifted_base = max_shifted_base


def _read_track_id(f, tkhd):
    try:
        f.seek(tkhd.offset + tkhd.hdr_len)
        payload = f.read(min(24, tkhd.size - tkhd.hdr_len))
    except OSError:
        return None
    if not payload:
        return None
    version = payload[0]
    if version == 0 and len(payload) >= 16:
        return struct.unpack(">I", payload[12:16])[0]
    if version == 1 and len(payload) >= 24:
        return struct.unpack(">I", payload[20:24])[0]
    return None


def _scan_children(f, start, end, parent_path, label, track, layout,
                   ancestor_offsets):
    """Strictly walk the children of one container.

    Each child header is validated against *end* (the parent boundary); a
    child crossing its parent raises PublishError with the atom path.
    """
    pos = start
    occurrences = {}
    while pos + 8 <= end:
        f.seek(pos)
        raw8 = f.read(8)
        size32, raw_name = struct.unpack(">I4s", raw8)
        ext = f.read(8) if size32 == 1 else None
        if size32 == 1 and (ext is None or len(ext) < 8):
            raise PublishError("truncated 64-bit box header",
                                atom_path=label, offset=pos)
        occ = occurrences.get(raw_name, 0) + 1
        occurrences[raw_name] = occ
        child_label = "%s/%s[%d]" % (label, raw_name.decode("latin1"), occ)
        name, hdr_len, size, box_end = _parse_header_bytes(
            raw8, ext, pos, end, child_label)
        box = Box(name, pos, hdr_len, size, box_end,
                  parent_path + (name,), child_label)
        layout.refs[pos] = box
        layout.parent[pos] = ancestor_offsets[-1]

        if box.name == b"trak" and parent_path == (b"moov",):
            track = TrackInfo(len(layout.tracks) + 1, box, child_label)
            layout.tracks.append(track)

        if track is not None:
            if parent_path[-1:] == (b"stbl",) and box.name in (
                    b"stco", b"co64", b"stsz", b"stz2", b"stsc"):
                track.tables[box.name] = box
            if box.name == b"tkhd" and parent_path == (b"moov", b"trak"):
                track.track_id = _read_track_id(f, box)

        if box.name in _OFFSET_TABLES:
            layout.offset_boxes.append(box)
            layout.track_by_offset[box.offset] = track
            # ancestor_offsets are moov .. stbl for this table's parent.
            layout.chain_by_offset[box.offset] = list(ancestor_offsets)

        if box.name in _CONTAINER_BOXES:
            skip = _FULL_CONTAINER_SKIP.get(box.name, 0)
            _scan_children(
                f, box.offset + box.hdr_len + skip, box.end, box.path,
                child_label, track, layout,
                ancestor_offsets + [box.offset])

        pos = box.end

    if pos < end:
        raise PublishError(
            "truncated box header or %d trailing byte(s) inside %s"
            % (end - pos, label), atom_path=label, offset=pos)


def inspect_layout(f, file_size):
    """Scan top-level boxes and the moov index tree.

    Raises :class:`PublishError` for structural problems.  Only small box
    references are retained (never table payloads).
    """
    top_boxes = []
    pos = 0
    while pos + 8 <= file_size:
        box = _read_box_header_at(f, pos, file_size, "<root>")
        label = box.name.decode("latin1")
        box = Box(box.name, box.offset, box.hdr_len, box.size, box.end,
                  (box.name,), label)
        top_boxes.append(box)
        pos = box.end
    if pos != file_size:
        raise PublishError(
            "truncated top-level box header or %d trailing byte(s) after "
            "the last complete box" % (file_size - pos), offset=pos)

    moov_indexes = [i for i, b in enumerate(top_boxes) if b.name == b"moov"]
    if not moov_indexes:
        raise PublishError("no 'moov' index atom found; not a "
                            "non-fragmented MP4/M4A file",
                            atom_path="moov")
    if len(moov_indexes) > 1:
        loc = ", ".join("moov@%d" % top_boxes[i].offset
                        for i in moov_indexes)
        raise PublishError("expected exactly one top-level 'moov' atom, "
                            "found %d (%s)" % (len(moov_indexes), loc),
                            atom_path="moov",
                            offset=top_boxes[moov_indexes[0]].offset)
    moov_index = moov_indexes[0]
    moov = top_boxes[moov_index]

    mdat_boxes = [b for b in top_boxes if b.name == b"mdat"]
    if not mdat_boxes:
        raise PublishError("no 'mdat' media data atom found; nothing to "
                            "publish", atom_path="mdat")
    if any(b.name == b"moof" for b in top_boxes):
        raise PublishError(
            "fragmented MP4 ('moof') is not supported by the publish "
            "entry; input must be non-fragmented", atom_path="moof")

    mdats = [MdatInfo(b, i, moov_index, moov.size)
             for i, b in enumerate(top_boxes) if b.name == b"mdat"]

    layout = Layout(file_size, top_boxes, moov, moov_index, mdats)
    layout.refs[moov.offset] = moov

    _scan_children(f, moov.offset + moov.hdr_len, moov.end,
                   (b"moov",), "moov", None, layout, [moov.offset])

    if not layout.tracks:
        raise PublishError("moov contains no 'trak' track atoms",
                            atom_path="moov")

    for track in layout.tracks:
        # Prefer 64-bit / stsz when both variants are present.
        track.offset_box = (track.tables.get(b"co64")
                            or track.tables.get(b"stco"))
        track.size_box = (track.tables.get(b"stsz")
                          or track.tables.get(b"stz2"))
        track.stsc_box = track.tables.get(b"stsc")
        if track.stsc_box is None:
            raise PublishError(
                "track %s is missing the 'stsc' sample-to-chunk table"
                % track.desc(),
                atom_path="moov/trak[%d]/mdia/minf/stbl/stsc" % track.no,
                track=track.desc())
        if track.size_box is None:
            raise PublishError(
                "track %s is missing the 'stsz'/'stz2' sample-size table"
                % track.desc(),
                atom_path="moov/trak[%d]/mdia/minf/stbl/stsz" % track.no,
                track=track.desc())
        if track.offset_box is None:
            raise PublishError(
                "track %s is missing the 'stco'/'co64' chunk-offset table"
                % track.desc(),
                atom_path="moov/trak[%d]/mdia/minf/stbl/stco" % track.no,
                track=track.desc())

    return layout


# ---------------------------------------------------------------------------
# Table planning and sample validation
# ---------------------------------------------------------------------------

def _table_count_and_check(f, box, entry_width, prefix):
    """Validate a versioned table's count field and entry extent.

    *prefix* is the payload length before the entry array (8 for
    stco/co64/stsc: version/flags + entry count; the count is always at
    payload offset 4).
    """
    data_off = box.offset + box.hdr_len
    payload_len = box.end - data_off
    if payload_len < prefix:
        raise PublishError(
            "table %s is truncated: only %d payload bytes, need at least "
            "%d" % (box.label, payload_len, prefix),
            atom_path=box.label, offset=box.offset)
    header = _read_exact_at(f, data_off, prefix, box.label)
    count = struct.unpack(">I", header[4:8])[0]
    if payload_len < prefix + entry_width * count:
        raise PublishError(
            "index entries in %s are truncated: entry count %d requires "
            "%d entry bytes but the atom payload only has %d bytes after "
            "the %d byte table header"
            % (box.label, count, entry_width * count,
               payload_len - prefix, prefix),
            atom_path=box.label, offset=box.offset)
    return count


def _read_exact_at(f, pos, count, label):
    f.seek(pos)
    return _read_exact(f, count, label)


class StscCursor(object):
    """Sequential cursor over stsc runs (first_chunk, spc, desc)."""

    def __init__(self, f, box):
        self.box = box
        self.count = _table_count_and_check(f, box, 12, 8)
        start = box.offset + box.hdr_len + 8
        self._records = _iter_records(
            f, start, self.count, ">III", 12, box.label)
        self._pending = next(self._records, None)
        self.first_chunk = None
        self.samples_per_chunk = 0

    def advance(self, chunk_no):
        while self._pending is not None and self._pending[0] <= chunk_no:
            self.first_chunk, self.samples_per_chunk, _desc = \
                self._pending
            self._pending = next(self._records, None)
        if self.first_chunk is None or self.first_chunk > chunk_no:
            raise PublishError(
                "stsc table %s has no run covering chunk %d"
                % (self.box.label, chunk_no), atom_path=self.box.label)
        if self.samples_per_chunk == 0:
            raise PublishError(
                "stsc entry in %s for chunk %d declares zero samples per "
                "chunk" % (self.box.label, chunk_no),
                atom_path=self.box.label)


class SizeCursor(object):
    """Sequential sample-size cursor for stsz or stz2."""

    def __init__(self, f, track):
        box = track.size_box
        self.box = box
        self.consumed = 0
        self.uniform = False
        self.uniform_size = 0
        self.count = 0
        self._iter = None

        data_off = box.offset + box.hdr_len
        payload_len = box.end - data_off
        if payload_len < 12:
            raise PublishError("sample-size table %s is truncated"
                                % box.label, atom_path=box.label,
                                offset=box.offset)
        head = _read_exact_at(f, data_off, 12, box.label)
        if box.name == b"stsz":
            self.uniform_size = struct.unpack(">I", head[4:8])[0]
            self.count = struct.unpack(">I", head[8:12])[0]
            if self.uniform_size != 0:
                self.uniform = True
            else:
                if payload_len < 12 + 4 * self.count:
                    raise PublishError(
                        "stsz sample-size array in %s is truncated: count "
                        "%d needs %d bytes but payload has %d"
                        % (box.label, self.count, 4 * self.count,
                           payload_len - 12),
                        atom_path=box.label, offset=box.offset)
                self._iter = _iter_u32(f, data_off + 12, self.count,
                                       box.label)
        else:  # stz2
            field_size = head[7]
            self.count = struct.unpack(">I", head[8:12])[0]
            if field_size not in (4, 8, 16):
                raise PublishError(
                    "stz2 field_size must be 4, 8 or 16, got %d in %s"
                    % (field_size, box.label), atom_path=box.label,
                    offset=box.offset)
            packed_bytes = (self.count * field_size + 7) // 8
            if payload_len < 12 + packed_bytes:
                raise PublishError(
                    "stz2 packed sizes in %s are truncated: count %d "
                    "field_size %d needs %d bytes but payload has %d"
                    % (box.label, self.count, field_size, packed_bytes,
                       payload_len - 12),
                    atom_path=box.label, offset=box.offset)
            self._iter = self._iter_stz2(f, data_off + 12, self.count,
                                         field_size, box.label)

    @staticmethod
    def _iter_stz2(f, start, count, field_size, label):
        f.seek(start)
        yielded = 0
        if field_size == 8:
            while yielded < count:
                n = min(BATCH_ENTRIES, count - yielded)
                for value in _read_exact(f, n, label):
                    yield value
                    yielded += 1
        elif field_size == 16:
            while yielded < count:
                n = min(BATCH_ENTRIES, count - yielded)
                raw = _read_exact(f, 2 * n, label)
                for value in struct.unpack(">%dH" % n, raw):
                    yield value
                    yielded += 1
        else:  # 4 bit packed, high nibble first
            while yielded < count:
                n_samples = min(BATCH_ENTRIES, count - yielded)
                n_bytes = (n_samples + 1) // 2
                raw = _read_exact(f, n_bytes, label)
                for byte in raw:
                    yield (byte >> 4) & 0x0F
                    yielded += 1
                    if yielded >= count:
                        return
                    yield byte & 0x0F
                    yielded += 1
                    if yielded >= count:
                        return

    def next_size(self):
        self.consumed += 1
        if self.uniform:
            return self.uniform_size
        try:
            return next(self._iter)
        except StopIteration:
            raise PublishError(
                "sample-size table %s ended after %d of %d declared samples"
                % (self.box.label, self.consumed - 1, self.count),
                atom_path=self.box.label)


def plan_offset_table(f, layout, box):
    """Stream an offset table and build its :class:`OffsetPlan`."""
    width = 8 if box.name == b"co64" else 4
    count = _table_count_and_check(f, box, width, 8)
    start = box.offset + box.hdr_len + 8
    values = (_iter_u64(f, start, count, box.label) if width == 8
              else _iter_u32(f, start, count, box.label))
    max_shifted = 0
    for value in values:
        mi = layout.find_mdat(value)
        if mi < 0:
            raise PublishError(
                "%s entry contains chunk offset %d (0x%x) that is not "
                "inside any mdat media atom"
                % (box.label, value, value), atom_path=box.label,
                offset=value)
        shifted = value + layout.mdat_d[mi]
        if shifted > max_shifted:
            max_shifted = shifted
    return OffsetPlan(box, count, width, max_shifted)


def validate_track_samples(src_path, layout, track):
    cf = open(src_path, "rb", buffering=BUFFER_SIZE)
    sf = open(src_path, "rb", buffering=BUFFER_SIZE)
    zf = open(src_path, "rb", buffering=BUFFER_SIZE)
    try:
        return _validate_track_samples_inner(cf, sf, zf, layout, track)
    finally:
        cf.close()
        sf.close()
        zf.close()


def _validate_track_samples_inner(f, sf, zf, layout, track):
    """Walk every sample of one track and prove it lies inside media.

    The canonical offset table is streamed here, so its OffsetPlan (with
    the maximum shifted base used for widening decisions) is built at
    the same time.
    """
    off_box = track.offset_box
    width = 8 if off_box.name == b"co64" else 4
    count = _table_count_and_check(f, off_box, width, 8)
    plan = OffsetPlan(off_box, count, width, 0)
    layout.plans[off_box.offset] = plan

    stsc = StscCursor(sf, track.stsc_box)
    sizes = SizeCursor(zf, track)
    desc = track.desc()

    off_start = off_box.offset + off_box.hdr_len + 8
    chunks = (_iter_u64(f, off_start, count, off_box.label) if width == 8
              else _iter_u32(f, off_start, count, off_box.label))

    total_samples = 0
    for chunk_no, base in enumerate(chunks, 1):
        stsc.advance(chunk_no)
        mi = layout.find_mdat(base)
        if mi < 0:
            raise PublishError(
                "track %s chunk %d: chunk offset %d (0x%x) in %s does "
                "not point inside any mdat media atom"
                % (desc, chunk_no, base, base, off_box.label),
                atom_path=off_box.label, offset=base, track=desc)
        shifted_base = base + layout.mdat_d[mi]
        if shifted_base > plan.max_shifted_base:
            plan.max_shifted_base = shifted_base

        pos = base
        for sample_in_chunk in range(stsc.samples_per_chunk):
            size = sizes.next_size()
            sample_no = total_samples + 1
            if size:
                end = pos + size
                mdat_start = layout.mdat_starts[mi]
                mdat_end = layout.mdat_ends[mi]
                if pos < mdat_start:
                    raise PublishError(
                        "track %s sample %d (chunk %d): offset %d (0x%x) "
                        "is before the mdat payload start %d"
                        % (desc, sample_no, chunk_no, pos, pos,
                           mdat_start),
                        atom_path=off_box.label, offset=pos, track=desc)
                if end > mdat_end:
                    raise PublishError(
                        "track %s sample %d (chunk %d, sample #%d in "
                        "chunk) range [%d, %d) is not fully contained in "
                        "mdat @%d ending at %d; sample length %d is "
                        "truncated by the media atom"
                        % (desc, sample_no, chunk_no, sample_in_chunk + 1,
                           pos, end, layout.mdats[mi].box.offset, mdat_end,
                           size),
                        atom_path=off_box.label, offset=pos, track=desc)
                pos = end
            total_samples += 1

    if sizes.consumed != sizes.count:
        raise PublishError(
            "track %s sample-count mismatch: %s declares %d samples but "
            "stsc/stco describe %d"
            % (desc, sizes.box.name.decode("latin1"), sizes.count,
               sizes.consumed),
            atom_path=sizes.box.label, track=desc)


# ---------------------------------------------------------------------------
# Layout resolution: widening decisions and size propagation
# ---------------------------------------------------------------------------

def resolve_layout(layout):
    """Decide stco->co64 promotions and compute output size adjustments."""
    stco_plans = [p for p in layout.plans.values() if p.width == 4]

    # Fixed point for the final moov size S.  Promoting a stco grows the
    # moov by 4 bytes per entry; promotion is required when the largest
    # patched offset (S + A) no longer fits uint32.
    convert = set()
    for _ in range(len(stco_plans) + 2):
        growth = sum(4 * p.count for p in stco_plans
                     if p.box.offset in convert)
        candidate_s = layout.moov.size + growth
        added = False
        for plan in stco_plans:
            off = plan.box.offset
            if off in convert:
                continue
            if candidate_s + plan.max_shifted_base > U32_MAX:
                convert.add(off)
                added = True
        if not added:
            break
    layout.convert = convert

    # Size delta per original box offset: a promoted table grows by 4 bytes
    # per entry; that growth propagates up the parent chain to every
    # containing box (stbl, minf, mdia, trak, moov).
    delta = {}

    def add_delta(off, amount):
        delta[off] = delta.get(off, 0) + amount

    def propagate_up(off, amount):
        parent = layout.parent.get(off)
        while parent is not None:
            add_delta(parent, amount)
            parent = layout.parent.get(parent)

    for off in convert:
        growth = 4 * layout.plans[off].count
        add_delta(off, growth)
        propagate_up(off, growth)
    layout.delta = delta

    # If an affected box's new total would exceed a 32-bit box size while
    # its original header was 8 bytes, its header must become a 16-byte
    # largesize header (+8 bytes to that box, propagated to its parents).
    # Each box widens at most once; iterate to a fixed point so a widening
    # ancestor can itself cross the threshold.
    widened = set()
    while True:
        changed = False
        for off in list(delta.keys()):
            if off in widened:
                continue
            ref = layout.refs.get(off)
            if ref is None or ref.hdr_len != 8:
                continue
            if ref.size + delta[off] > U32_MAX:
                widened.add(off)
                add_delta(off, 8)
                propagate_up(off, 8)
                changed = True
        if not changed:
            break

    layout.S = layout.moov.size + delta.get(layout.moov.offset, 0)

    # Containers on the path to any offset table must be recursed into so
    # entry patching can happen; all other subtrees are copied verbatim.
    walk = set()
    for chain_offsets in layout.chain_by_offset.values():
        for anc_off in chain_offsets:
            if anc_off != layout.moov.offset:
                walk.add(anc_off)
    layout.walk = walk

    first_mdat_index = layout.mdats[0].top_index
    q = layout.moov_index
    layout.prefix = [b for i, b in enumerate(layout.top_boxes)
                     if i < first_mdat_index and i != q]
    layout.suffix = [b for i, b in enumerate(layout.top_boxes)
                     if i >= first_mdat_index and i != q]


# ---------------------------------------------------------------------------
# Streaming writer
# ---------------------------------------------------------------------------

def _copy_range(fin, fout, offset, length):
    fin.seek(offset)
    remaining = length
    while remaining > 0:
        chunk = fin.read(min(BUFFER_SIZE, remaining))
        if not chunk:
            raise PublishError("unexpected end of source while copying "
                                "bytes at offset %d" % offset, offset=offset)
        fout.write(chunk)
        remaining -= len(chunk)


def _copy_current(fin, fout, length):
    remaining = length
    while remaining > 0:
        chunk = fin.read(min(BUFFER_SIZE, remaining))
        if not chunk:
            raise PublishError("unexpected end of source while copying box "
                                "payload")
        fout.write(chunk)
        remaining -= len(chunk)


def _patch_batch(fin, fout, box, layout, in_width, out_width, count):
    """Read *count* entries (width *in_width*), patch and write them.

    *out_width* is 8 when a stco is being promoted to co64, otherwise it
    equals *in_width*.
    """
    remaining = count
    while remaining > 0:
        n = min(BATCH_ENTRIES, remaining)
        raw = _read_exact(fin, in_width * n, box.label)
        if in_width == 4:
            values = struct.unpack(">%dI" % n, raw)
        else:
            values = struct.unpack(">%dQ" % n, raw)
        patched = []
        append = patched.append
        s = layout.S
        ds = layout.mdat_d
        starts = layout.mdat_starts
        ends = layout.mdat_ends
        for value in values:
            mi = bisect.bisect_right(starts, value) - 1
            # Validation proved the entry is inside an mdat; guard anyway.
            if mi < 0 or value >= ends[mi]:
                raise PublishError(
                    "chunk offset %d in %s escaped its mdat during write"
                    % (value, box.label), atom_path=box.label,
                    offset=value)
            append(value + s + ds[mi])
        if out_width == 4:
            fout.write(struct.pack(">%dI" % n, *patched))
        else:
            fout.write(struct.pack(">%dQ" % n, *patched))
        remaining -= n


def _write_converted_stco(fin, fout, box, layout):
    """Rewrite a promoted stco as co64 with widened patched entries."""
    plan = layout.plans[box.offset]
    fc = _read_exact(fin, 8, box.label)  # version/flags + count
    new_total = box.size + layout.delta.get(box.offset, 0)
    fout.write(_render_header(b"co64", new_total, box.hdr_len))
    fout.write(fc)
    _patch_batch(fin, fout, box, layout, 4, 8, plan.count)
    if fin.tell() != box.offset + box.size:
        raise PublishError(
            "converted stco %s did not consume its declared range"
            % box.label, atom_path=box.label, offset=box.offset)


def _emit_children(fin, fout, end, layout):
    """Sequential recursive emitter that patches index tables."""
    while True:
        pos = fin.tell()
        if pos >= end:
            break
        if end - pos < 8:
            raise PublishError("truncated box header while writing index",
                                offset=pos)
        raw8 = _read_exact(fin, 8, "moov")
        size32, name = struct.unpack(">I4s", raw8)
        head_parts = [raw8]
        hdr_len = 8
        if size32 == 1:
            ext = _read_exact(fin, 8, "moov")
            head_parts.append(ext)
            size = struct.unpack(">Q", ext)[0]
            hdr_len = 16
            if size < 16:
                raise PublishError("invalid 64-bit box size while writing",
                                    offset=pos)
        elif size32 == 0:
            size = end - pos
        else:
            if size32 < 8:
                raise PublishError("invalid box size while writing",
                                    offset=pos)
            size = size32
        box_end = pos + size
        if box_end > end:
            raise PublishError(
                "box %r at offset %d overruns parent boundary %d while "
                "writing" % (name.decode("latin1"), pos, box_end, end),
                offset=pos)
        head_bytes = b"".join(head_parts)
        box = Box(name, pos, hdr_len, size, box_end, None,
                  name.decode("latin1"))

        if pos in layout.convert and name == b"stco":
            _write_converted_stco(fin, fout, box, layout)
        elif name in _OFFSET_TABLES and pos in layout.plans:
            # Width-preserving patch: original header stays valid.
            fout.write(head_bytes)
            fout.write(_read_exact(fin, 8, box.label))  # full box + count
            plan = layout.plans[pos]
            _patch_batch(fin, fout, box, layout, plan.width,
                         plan.width, plan.count)
            if fin.tell() != box_end:
                raise PublishError(
                    "offset table %s did not consume its declared range"
                    % box.label, atom_path=box.label, offset=pos)
        elif pos in layout.walk:
            new_size = size + layout.delta.get(pos, 0)
            fout.write(_render_header(name, new_size, hdr_len))
            skip = _FULL_CONTAINER_SKIP.get(name, 0)
            if skip:
                _copy_current(fin, fout, skip)
            _emit_children(fin, fout, box_end, layout)
            if fin.tell() != box_end:
                raise PublishError(
                    "box %r at offset %d did not consume exactly its "
                    "declared range" % (name.decode("latin1"), pos),
                    offset=pos)
        else:
            # Unchanged subtree: header and payload copied verbatim.
            fout.write(head_bytes)
            _copy_current(fin, fout, size - hdr_len)


def write_published(fin, fout, layout):
    # Boxes before the first mdat (old moov excluded), verbatim.
    for box in layout.prefix:
        _copy_range(fin, fout, box.offset, box.size)

    # New moov with the final size and a transformed tree.
    moov = layout.moov
    fin.seek(moov.offset)
    fin.read(moov.hdr_len)
    fout.write(_render_header(b"moov", layout.S, moov.hdr_len))
    _emit_children(fin, fout, moov.end, layout)
    if fin.tell() != moov.end:
        raise PublishError("moov rewrite did not consume the full moov",
                            atom_path="moov", offset=moov.offset)

    # Media boxes and remaining top-level boxes, verbatim, in order.
    for box in layout.suffix:
        _copy_range(fin, fout, box.offset, box.size)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def publish(src, dst):
    """Publish a recorded non-fragmented MP4/M4A to *dst*.

    The source file *src* is never modified.  The result *dst* is a normal
    MP4 in which the complete ``moov`` playback index precedes the first
    ``mdat`` media data.  Encoded samples, their order and the timeline
    are preserved exactly; Mutagen-readable tags and chapters are kept.

    The call is streaming with bounded memory (tables with tens of
    millions of entries are handled without materialising them) and may be
    invoked repeatedly in the same process.

    On failure :class:`PublishError` is raised with the offending atom or
    track location; no destination file is created or replaced.

    Returns the destination path.
    """
    # Normalise to str: path-like objects and bytes paths are both
    # accepted (Mutagen itself accepts either); the temporary-file helpers
    # below use str prefixes/suffixes.
    src_path = os.fsdecode(os.fspath(src))
    dst_path = os.fsdecode(os.fspath(dst))

    if not os.path.isfile(src_path):
        raise PublishError("source MP4 does not exist or is not a regular "
                            "file: %r" % (src_path,))

    dst_abs = os.path.abspath(dst_path)
    dst_dir = os.path.dirname(dst_abs) or os.curdir
    if not os.path.isdir(dst_dir):
        raise PublishError("destination directory does not exist: %r"
                            % dst_dir)

    if os.path.exists(dst_path):
        same = False
        try:
            same = os.path.samefile(src_path, dst_path)
        except OSError:
            same = os.path.abspath(src_path) == dst_abs
        if same:
            raise PublishError(
                "destination %r is the same file as source %r; publish "
                "to a different target path" % (dst_path, src_path))
    elif os.path.abspath(src_path) == dst_abs:
        raise PublishError("destination and source are the same path: %r"
                            % src_path)

    tmp_path = None
    try:
        with open(src_path, "rb", buffering=BUFFER_SIZE) as fin:
            file_size = os.fstat(fin.fileno()).st_size
            layout = inspect_layout(fin, file_size)

            # Canonical offset tables are streamed while validating
            # samples (their plans are built there); plan any extra
            # offset tables (e.g. a redundant sibling) separately.
            canonical = {t.offset_box.offset for t in layout.tracks
                         if t.offset_box is not None}
            for ob in layout.offset_boxes:
                if ob.offset not in canonical and \
                        ob.offset not in layout.plans:
                    layout.plans[ob.offset] = plan_offset_table(
                        fin, layout, ob)

            for track in layout.tracks:
                validate_track_samples(src_path, layout, track)

            resolve_layout(layout)

            fd, tmp_path = tempfile.mkstemp(
                prefix=".mutagen-publish-", suffix=".tmp", dir=dst_dir)
            # mkstemp defaults to 0600; give the published copy the same
            # permission bits as the source recording.
            try:
                src_mode = stat.S_IMODE(os.fstat(fin.fileno()).st_mode)
                os.fchmod(fd, src_mode)
            except OSError:
                pass
            os.close(fd)
            with open(tmp_path, "wb", buffering=BUFFER_SIZE) as fout:
                write_published(fin, fout, layout)
                fout.flush()

        os.replace(tmp_path, dst_path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    return dst_path


# Explicit fast-start aliases.
publish_file = publish
publish_mp4 = publish
publish_faststart = publish
faststart = publish


def _main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) != 2:
        sys.stderr.write(
            "usage: python -m mutagen.mp4.publish SRC.mp4 DST.mp4\n")
        return 2
    try:
        publish(argv[0], argv[1])
    except PublishError as exc:
        sys.stderr.write("mutagen-publish: %s\n" % exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())

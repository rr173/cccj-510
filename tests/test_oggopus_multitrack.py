"""Tests for streaming multi-track Ogg Opus ingestion.

These tests build small, standards-shaped Ogg Opus multiplex groups in
memory (RFC 3533 pages, RFC 7845 timing, RFC 6716 packet framing) and
exercise the chunk-feeding receiver, per-track isolation, position
reporting and early delivery guarantees.  The real upstream
``tests/data/example.opus`` fixture is used for a byte-identity check.
"""

import os
import struct
import tempfile
from io import BytesIO

from tests import TestCase, DATA_DIR

from mutagen import MutagenError
from mutagen.ogg import OggPage
from mutagen.oggopus import OggOpus
from mutagen.oggopus import (
    OggOpusMultiTrackReceiver,
    MultiTrackOggOpusReceiver,
    split_ogg_opus,
    split_ogg_opus_file,
    OggOpusTrackError,
    OggPageIngestError,
    OggPageCrcError,
    OggCapturePatternError,
    OggPageTruncatedError,
    parse_opus_packet,
)
from mutagen.oggopus_multitrack import (
    OggOpusMultiTrackReceiver as CanonicalReceiver,
    _OpusFramingError,
    main as module_main,
)
from mutagen._tools import oggmultisplit


SER_A = 0x11111111
SER_B = 0x22222222
SER_C = 0x33333333


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def opus_head(channels=1, pre_skip=312, rate=48000, gain=0, family=0,
              version=1):
    return b"OpusHead" + struct.pack(
        "<BBHIhB", version, channels, pre_skip, rate, gain, family)


def opus_tags(vendor="test-vendor", comments=(("TITLE", "t"),)):
    body = struct.pack("<I", len(vendor)) + vendor.encode("utf-8")
    body += struct.pack("<I", len(comments))
    for key, value in comments:
        comment = ("%s=%s" % (key, value)).encode("utf-8")
        body += struct.pack("<I", len(comment)) + comment
    return b"OpusTags" + body


def code0_packet(config=15, stereo=0, payload_len=16):
    """A valid code-0 Opus packet (one frame, TOC config selects duration)."""
    toc = ((config & 0x1F) << 3) | ((stereo & 1) << 2)
    return bytes([toc]) + b"\x00" * payload_len


def build_track_pages(serial, *, channels=1, pre_skip=312, title="T",
                      audio_count=5, frame_samples=960, config=15,
                      stereo=0, end_trim=0, packets_per_page=2):
    """Build a complete single-serial Ogg Opus stream as raw page bytes.

    Granules follow RFC 7845: exact cumulative packet duration on every
    non-EOS audio page; ``end_trim`` samples are removed from the EOS
    granule (must not exceed the last packet duration).
    """

    pages = []

    page = OggPage()
    page.serial = serial
    page.sequence = 0
    page.first = True
    page.packets = [opus_head(channels=channels, pre_skip=pre_skip)]
    page.position = 0
    pages.append(page.write())

    page = OggPage()
    page.serial = serial
    page.sequence = 1
    page.packets = [opus_tags(comments=(("TITLE", title),
                                        ("SERIAL", str(serial))))]
    page.position = 0
    pages.append(page.write())

    packets = [code0_packet(config=config, stereo=stereo,
                            payload_len=16 + i)
               for i in range(audio_count)]
    seq = 2
    cumulative = 0
    index = 0
    while index < len(packets):
        group = packets[index:index + packets_per_page]
        index += len(group)
        is_eos = index >= len(packets)
        page_duration = frame_samples * len(group)
        cumulative += page_duration

        page = OggPage()
        page.serial = serial
        page.sequence = seq
        page.packets = group
        if is_eos:
            page.last = True
            page.position = cumulative - end_trim
        else:
            page.position = cumulative
        pages.append(page.write())
        seq += 1

    return pages


def mux_round_robin(page_lists):
    """Interleave page lists round-robin by page index.

    ``page_lists`` is an ordered mapping serial -> list of raw pages.
    Returns ``(data, entries)`` where entries describe every page in
    byte order.
    """

    data = bytearray()
    entries = []
    max_pages = max(len(pages) for pages in page_lists.values())
    for page_index in range(max_pages):
        for serial, pages in page_lists.items():
            if page_index < len(pages):
                raw = pages[page_index]
                entries.append({
                    "serial": serial, "page_index": page_index,
                    "offset": len(data), "raw": raw})
                data += raw
    return bytes(data), entries


def read_pages(data):
    """Parse ``data`` into dicts with the mutagen OggPage object."""

    stream = BytesIO(data)
    result = []
    while True:
        try:
            page = OggPage(stream)
        except EOFError:
            break
        result.append({
            "serial": page.serial,
            "sequence": page.sequence,
            "offset": page.offset,
            "raw": data[page.offset:page.offset + page.size],
            "page": page,
        })
    return result


def rebuild_with_mutation(data, entry, mutate):
    """Replace one page (matched by offset) after mutating its OggPage.

    Returns ``(new_data, new_offset)`` where ``new_offset`` is the
    offset of the rebuilt page in the new byte stream.
    """

    pages = read_pages(data)
    out = bytearray()
    new_offset = None
    for item in pages:
        if item["offset"] == entry["offset"] and \
                item["serial"] == entry["serial"]:
            mutate(item["page"])
            raw = item["page"].write()
            new_offset = len(out)
            out += raw
        else:
            out += item["raw"]
    assert new_offset is not None
    return bytes(out), new_offset


def feed_chunks(receiver, data, size):
    delivered = []
    for start in range(0, len(data), size):
        delivered.extend(receiver.feed(data[start:start + size]))
    return delivered


def good_mux():
    """A deterministic two-track multiplex group (mono live + stereo)."""

    live = build_track_pages(
        SER_A, channels=1, pre_skip=480, title="FOH-Live",
        audio_count=5, frame_samples=960, config=15, stereo=0)
    monitor = build_track_pages(
        SER_B, channels=2, pre_skip=312, title="Monitor-Return",
        audio_count=4, frame_samples=960, config=15, stereo=1,
        end_trim=960)
    return mux_round_robin({SER_A: live, SER_B: monitor})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TOggOpusMultiTrack(TestCase):

    def test_class_aliases_and_error_hierarchy(self):
        self.assertIs(OggOpusMultiTrackReceiver, CanonicalReceiver)
        self.assertIs(MultiTrackOggOpusReceiver, CanonicalReceiver)
        self.assertTrue(issubclass(OggPageIngestError, MutagenError))
        self.assertFalse(issubclass(OggOpusTrackError, OggPageIngestError))
        self.assertTrue(issubclass(OggOpusTrackError, MutagenError))
        self.assertTrue(issubclass(OggPageCrcError, OggPageIngestError))
        self.assertTrue(issubclass(OggCapturePatternError,
                                   OggPageIngestError))
        self.assertTrue(issubclass(OggPageTruncatedError,
                                   OggPageIngestError))

    def test_two_tracks_every_chunk_size(self):
        data, _ = good_mux()
        for chunk_size in (1, 2, 3, 7, 64, 255, 256, 1000, len(data)):
            receiver = OggOpusMultiTrackReceiver()
            feed_chunks(receiver, data, chunk_size)
            receiver.finish()
            self.assertEqual(receiver.errors, [],
                             "chunk=%d errors=%r" % (chunk_size,
                                                     receiver.errors))
            self.assertIsNone(receiver.fatal_error)
            self.assertEqual(set(receiver.tracks), {SER_A, SER_B})

            live = receiver.tracks[SER_A]
            monitor = receiver.tracks[SER_B]
            self.assertEqual(live.channels, 1)
            self.assertEqual(live.pre_skip, 480)
            # 5 x 960 nominal, no end trim; valid = granule - pre_skip.
            self.assertEqual(live.valid_samples, 5 * 960 - 480)
            self.assertAlmostEqual(live.duration,
                                   live.valid_samples / 48000.0)
            self.assertEqual(monitor.channels, 2)
            self.assertEqual(monitor.pre_skip, 312)
            # 4 x 960 nominal, last frame (960) trimmed on EOS.
            self.assertEqual(monitor.valid_samples,
                             4 * 960 - 960 - 312)

    def test_random_chunking(self):
        import random
        data, _ = good_mux()
        rng = random.Random(20261208)
        receiver = OggOpusMultiTrackReceiver()
        pos = 0
        while pos < len(data):
            size = rng.randint(1, 47)
            receiver.feed(data[pos:pos + size])
            pos += size
        receiver.finish()
        self.assertEqual(receiver.errors, [])
        self.assertEqual(set(receiver.tracks), {SER_A, SER_B})

    def test_extracted_bytes_are_verbatim_pages(self):
        data, entries = good_mux()
        result = split_ogg_opus(data)
        self.assertTrue(result.ok)
        live_pages = [e["raw"] for e in entries if e["serial"] == SER_A]
        monitor_pages = [e["raw"] for e in entries if e["serial"] == SER_B]
        self.assertEqual(result[SER_A].data, b"".join(live_pages))
        self.assertEqual(result[SER_B].data, b"".join(monitor_pages))
        self.assertEqual(result[SER_A].page_count, len(live_pages))
        self.assertEqual(result[SER_B].page_count, len(monitor_pages))

    def test_tags_and_standard_reader(self):
        data, _ = good_mux()
        result = split_ogg_opus(data)
        with tempfile.TemporaryDirectory() as tmp:
            paths = result.write_tracks(tmp, "%(serial)d.opus")
            self.assertEqual(len(paths), 2)
            for track in result.delivered:
                path = os.path.join(tmp, "%d.opus" % track.serial)
                track.write(path)
                audio = OggOpus(path)
                self.assertEqual(audio.info.channels, track.channels)
                self.assertAlmostEqual(audio.info.length, track.duration,
                                       places=9)
                self.assertEqual(audio.tags["TITLE"],
                                 ["FOH-Live" if track.serial == SER_A
                                  else "Monitor-Return"])
                self.assertTrue(audio.tags.vendor.startswith("test-vendor"))
            # The convenience tag property works without touching disk.
            self.assertEqual(result[SER_A].tags["TITLE"], ["FOH-Live"])
            self.assertEqual(result[SER_B].tags["SERIAL"],
                             [str(SER_B)])

    def test_claim_and_contains(self):
        data, _ = good_mux()
        receiver = OggOpusMultiTrackReceiver()
        delivered = receiver.feed(data)
        receiver.finish()
        self.assertEqual({t.serial for t in delivered}, {SER_A, SER_B})
        self.assertIn(SER_A, receiver)
        track = receiver.get_track(SER_A)
        self.assertIs(receiver[SER_A], track)
        claimed = receiver.claim_track(SER_B)
        self.assertEqual(claimed.serial, SER_B)
        self.assertNotIn(SER_B, receiver)
        self.assertRaises(KeyError, receiver.get_track, SER_B)

    def test_real_example_opus_single_track_byte_identical(self):
        with open(os.path.join(DATA_DIR, "example.opus"), "rb") as handle:
            data = handle.read()
        result = split_ogg_opus(data)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(len(result.tracks), 1)
        track = result.delivered[0]
        self.assertEqual(track.data, data)
        # The fixture has pre-skip 65535 and EOS granule 610561, matching
        # the value mutagen's OggOpusInfo derives its 11.35 s length from.
        self.assertEqual(track.pre_skip, 65535)
        self.assertEqual(track.final_granule, 610561)
        self.assertEqual(track.valid_samples, 610561 - 65535)
        audio = OggOpus(BytesIO(track.data))
        self.assertAlmostEqual(audio.info.length, 11.354708333333333,
                               places=5)

    def test_empty_input(self):
        receiver = OggOpusMultiTrackReceiver()
        self.assertEqual(receiver.feed(b""), [])
        tracks = receiver.finish()
        self.assertEqual(tracks, {})
        self.assertIsNone(receiver.fatal_error)
        self.assertEqual(receiver.errors, [])
        result = split_ogg_opus(b"")
        self.assertTrue(result.ok)
        self.assertEqual(len(result.tracks), 0)

    def test_file_api_with_tiny_chunks(self):
        data, _ = good_mux()
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            result = split_ogg_opus_file(path, chunk_size=3)
            self.assertTrue(result.ok, result.errors)
            self.assertEqual(set(result.tracks), {SER_A, SER_B})
        finally:
            os.unlink(path)

    def test_context_manager_finishes(self):
        data, _ = good_mux()
        with OggOpusMultiTrackReceiver() as receiver:
            receiver.feed(data)
            self.assertFalse(receiver.finished)
        self.assertTrue(receiver.finished)
        self.assertEqual(set(receiver.tracks), {SER_A, SER_B})

    def test_callbacks(self):
        data, _ = good_mux()
        delivered = []
        errors = []
        receiver = OggOpusMultiTrackReceiver(
            on_deliver=delivered.append, on_error=errors.append)
        receiver.feed(data)
        receiver.finish()
        self.assertEqual({t.serial for t in delivered}, {SER_A, SER_B})
        self.assertEqual(errors, [])

    # -- early delivery / partial upload -----------------------------------

    def test_live_track_delivered_before_monitor_and_survives_later_error(self):
        # Give the live track fewer pages so its EOS page comes first in
        # the round-robin byte order.
        live = build_track_pages(
            SER_A, channels=1, pre_skip=0, title="Live", audio_count=2,
            packets_per_page=2)  # head, tags, one EOS audio page = 3 pages
        monitor = build_track_pages(
            SER_B, channels=2, pre_skip=312, title="Return",
            audio_count=6, packets_per_page=2)  # more pages, EOS later
        data, _ = mux_round_robin({SER_A: live, SER_B: monitor})
        pages = read_pages(data)
        live_eos = next(p for p in pages if p["serial"] == SER_A
                        and p["page"].last)
        cut = live_eos["offset"] + len(live_eos["raw"])

        receiver = OggOpusMultiTrackReceiver()
        # Feed exactly through the live EOS page, one byte at a time.
        for i in range(cut):
            receiver.feed(data[i:i + 1])
        self.assertIn(SER_A, receiver.tracks)
        self.assertNotIn(SER_B, receiver.tracks)
        live_bytes = receiver[SER_A].data
        # The delivered file is independently readable.
        audio = OggOpus(BytesIO(live_bytes))
        self.assertEqual(audio.info.channels, 1)
        self.assertEqual(audio.tags["TITLE"], ["Live"])

        # A later CRC-bad page belongs to the still-open recording.
        bad = OggPage()
        bad.serial = SER_B
        bad.sequence = 100
        bad.packets = [b"\x78" + b"\x00" * 10]
        bad.position = 0
        bad_raw = bytearray(bad.write())
        bad_raw[30] ^= 0xFF
        receiver.feed(bytes(bad_raw))

        self.assertIsInstance(receiver.fatal_error, OggPageCrcError)
        # Already delivered live recording is immutable and still usable.
        self.assertIn(SER_A, receiver.tracks)
        self.assertEqual(receiver[SER_A].data, live_bytes)
        self.assertNotIn(SER_B, receiver.tracks)
        OggOpus(BytesIO(receiver[SER_A].data))

        # The same receiver object (same process) serves the next good
        # recording after reset.
        receiver.reset()
        good, _ = good_mux()
        feed_chunks(receiver, good, 17)
        receiver.finish()
        self.assertEqual(set(receiver.tracks), {SER_A, SER_B})
        self.assertEqual(receiver.errors, [])
        self.assertIsNone(receiver.fatal_error)

    def test_unfinished_track_at_finish_is_not_delivered(self):
        live = build_track_pages(SER_A, title="Live", audio_count=2)
        monitor = build_track_pages(SER_B, title="Return", audio_count=4)
        # Concatenate the complete live stream with the monitor stream
        # minus its final (EOS) page.
        monitor_pages = monitor
        incomplete = b"".join(live) + b"".join(monitor_pages[:-1])
        receiver = OggOpusMultiTrackReceiver()
        feed_chunks(receiver, incomplete, 11)
        receiver.finish()
        self.assertIn(SER_A, receiver.tracks)
        self.assertNotIn(SER_B, receiver.tracks)
        monitor_errors = [e for e in receiver.errors if e.serial == SER_B]
        self.assertEqual(len(monitor_errors), 1)
        self.assertEqual(monitor_errors[0].reason, "missing_eos")
        self.assertIsNotNone(monitor_errors[0].offset)
        self.assertIn(str(SER_B), str(monitor_errors[0]))

    # -- recording-wide Ogg page errors ------------------------------------

    def test_bad_capture_pattern_reports_offset(self):
        data, _ = good_mux()
        pages = read_pages(data)
        cut = pages[3]["offset"] + len(pages[3]["raw"])
        corrupted = data[:cut] + b"NOTOGGS!" + data[cut:]

        result = split_ogg_opus(corrupted)
        self.assertIsInstance(result.fatal_error, OggCapturePatternError)
        self.assertEqual(result.fatal_error.offset, cut)
        self.assertEqual(result.fatal_error.reason,
                         "bad_capture_pattern")
        self.assertIn(str(cut), str(result.fatal_error))

        # Strict mode raises while feeding byte-by-byte.
        receiver = OggOpusMultiTrackReceiver(raise_on_error=True)
        raised = None
        for i in range(len(corrupted)):
            try:
                receiver.feed(corrupted[i:i + 1])
            except OggCapturePatternError as error:
                raised = error
                break
        self.assertIsNotNone(raised)
        self.assertEqual(raised.offset, cut)

    def test_bad_capture_at_start(self):
        result = split_ogg_opus(b"XXXX" + good_mux()[0])
        self.assertIsInstance(result.fatal_error, OggCapturePatternError)
        self.assertEqual(result.fatal_error.offset, 0)

    def test_truncated_page_reports_page_start(self):
        data, _ = good_mux()
        pages = read_pages(data)
        last = pages[-1]
        truncated = data[:last["offset"] + len(last["raw"]) // 3]

        receiver = OggOpusMultiTrackReceiver()
        receiver.feed(truncated)
        self.assertIsNone(receiver.fatal_error)  # may still get more bytes
        receiver.finish()
        self.assertIsInstance(receiver.fatal_error, OggPageTruncatedError)
        self.assertEqual(receiver.fatal_error.offset, last["offset"])
        self.assertEqual(receiver.fatal_error.reason, "page_truncated")

        strict = OggOpusMultiTrackReceiver(raise_on_error=True)
        strict.feed(truncated)
        self.assertRaises(OggPageTruncatedError, strict.finish)

    def test_crc_failure_reports_position_and_serial(self):
        data, _ = good_mux()
        pages = read_pages(data)
        target = next(p for p in pages if not p["page"].last)
        corrupted = bytearray(data)
        corrupted[target["offset"] + 30] ^= 0x01

        receiver = OggOpusMultiTrackReceiver()
        receiver.feed(bytes(corrupted))
        self.assertIsInstance(receiver.fatal_error, OggPageCrcError)
        self.assertTrue(receiver.aborted)
        self.assertEqual(receiver.fatal_error.offset, target["offset"])
        self.assertEqual(receiver.fatal_error.serial, target["serial"])
        self.assertEqual(receiver.fatal_error.reason, "crc_mismatch")

        strict = OggOpusMultiTrackReceiver(raise_on_error=True)
        self.assertRaises(OggPageCrcError, strict.feed, bytes(corrupted))

    # -- per-track isolation -------------------------------------------------

    def test_sequence_gap_isolated_to_track(self):
        data, _ = good_mux()
        pages = read_pages(data)
        victim = next(
            p for p in pages
            if p["serial"] == SER_A and p["sequence"] == 2)
        corrupted, new_offset = rebuild_with_mutation(
            data, victim,
            lambda page: setattr(page, "sequence", page.sequence + 1))

        result = split_ogg_opus(corrupted)
        self.assertIsNone(result.fatal_error)
        a_errors = [e for e in result.errors if e.serial == SER_A]
        self.assertEqual(len(a_errors), 1)
        self.assertEqual(a_errors[0].reason, "sequence_gap")
        self.assertEqual(a_errors[0].offset, new_offset)
        self.assertNotIn(SER_A, result.tracks)
        self.assertIn(SER_B, result.tracks)

    def test_continuation_flag_without_pending_is_track_error(self):
        data, _ = good_mux()
        pages = read_pages(data)
        victim = next(
            p for p in pages
            if p["serial"] == SER_B and not p["page"].continued)
        corrupted, _ = rebuild_with_mutation(
            data, victim, lambda page: setattr(page, "continued", True))
        result = split_ogg_opus(corrupted)
        b_errors = [e for e in result.errors if e.serial == SER_B]
        self.assertEqual(len(b_errors), 1)
        self.assertEqual(b_errors[0].reason,
                         "continuation_without_pending_packet")
        self.assertNotIn(SER_B, result.tracks)
        self.assertIn(SER_A, result.tracks)

    def test_cross_page_packet_reassembled_and_bad_continuation(self):
        big_packet = bytes([0x7B, 0x04]) + b"\xAA" * 2000  # CBR code3, 4x960
        self.assertEqual(parse_opus_packet(big_packet).duration_samples,
                         3840)

        head_page = OggPage()
        head_page.serial = SER_C
        head_page.sequence = 0
        head_page.first = True
        head_page.packets = [opus_head(channels=1, pre_skip=0)]
        head_page.position = 0

        tags_page = OggPage()
        tags_page.serial = SER_C
        tags_page.sequence = 1
        tags_page.packets = [opus_tags()]
        tags_page.position = 0

        audio_pages = OggPage.from_packets(
            [big_packet], sequence=2, default_size=300, wiggle_room=0)
        for index, page in enumerate(audio_pages):
            page.serial = SER_C
            if index == len(audio_pages) - 1:
                page.last = True
                page.position = 3840
            else:
                page.position = -1

        data = (head_page.write() + tags_page.write() +
                b"".join(page.write() for page in audio_pages))
        result = split_ogg_opus(data)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(len(result.tracks), 1)
        track = result[SER_C]
        self.assertEqual(track.audio_packet_count, 1)
        self.assertEqual(track.valid_samples, 3840)
        audio = OggOpus(BytesIO(track.data))
        self.assertAlmostEqual(audio.info.length, 0.08, places=6)
        self.assertEqual(audio.tags["TITLE"], ["t"])

        # Clearing the continuation flag on a real continuation page must
        # be reported as a cross-page continuation error.
        pages = read_pages(data)
        cont = next(p for p in pages if p["page"].continued)
        corrupted, _ = rebuild_with_mutation(
            data, cont, lambda page: setattr(page, "continued", False))
        bad_result = split_ogg_opus(corrupted)
        self.assertTrue(any(e.reason == "missing_continuation_flag"
                            for e in bad_result.errors))
        self.assertEqual(len(bad_result.tracks), 0)

    def test_malformed_opus_frame_length_isolated(self):
        data, _ = good_mux()
        pages = read_pages(data)
        victim = next(
            p for p in pages
            if p["serial"] == SER_A and len(p["page"].packets) >= 2
            and not p["page"].packets[0].startswith(b"Opus"))
        bad_packet = bytes([0x7A, 200]) + b"\x00" * 3  # code2, N1=200
        # The declared first-frame length (200) exceeds the bytes left.
        def mutate(page):  # noqa: E306
            page.packets = [bad_packet] + page.packets[1:]
        corrupted, new_offset = rebuild_with_mutation(data, victim, mutate)

        result = split_ogg_opus(corrupted)
        a_errors = [e for e in result.errors if e.serial == SER_A]
        self.assertEqual(len(a_errors), 1)
        self.assertEqual(a_errors[0].reason, "frame_length_out_of_range")
        self.assertEqual(a_errors[0].offset, new_offset)
        self.assertIn(str(new_offset), str(a_errors[0]))
        self.assertNotIn(SER_A, result.tracks)
        self.assertIn(SER_B, result.tracks)

    def test_granule_mismatch_isolated(self):
        data, _ = good_mux()
        pages = read_pages(data)
        victim = next(p for p in pages if p["serial"] == SER_A
                      and p["page"].position > 0 and not p["page"].last)
        corrupted, new_offset = rebuild_with_mutation(
            data, victim,
            lambda page: setattr(page, "position", page.position + 1234))
        result = split_ogg_opus(corrupted)
        a_errors = [e for e in result.errors if e.serial == SER_A]
        self.assertEqual(len(a_errors), 1)
        self.assertEqual(a_errors[0].reason, "granule_mismatch")
        self.assertEqual(a_errors[0].offset, new_offset)
        self.assertNotIn(SER_A, result.tracks)
        self.assertIn(SER_B, result.tracks)

    def test_eos_granule_beyond_packet_duration_rejected(self):
        data, _ = good_mux()
        pages = read_pages(data)
        victim = next(p for p in pages if p["serial"] == SER_B
                      and p["page"].last)
        corrupted, _ = rebuild_with_mutation(
            data, victim,
            lambda page: setattr(page, "position", page.position + 100000))
        result = split_ogg_opus(corrupted)
        b_errors = [e for e in result.errors if e.serial == SER_B]
        self.assertTrue(b_errors and b_errors[0].reason in (
            "granule_exceeds_packet_duration", "granule_mismatch"))
        self.assertNotIn(SER_B, result.tracks)
        self.assertIn(SER_A, result.tracks)

    # -- Opus packet parser unit checks -------------------------------------

    def test_parse_opus_packet_framing(self):

        def expect_reason(packet, reason):
            try:
                parse_opus_packet(packet)
            except _OpusFramingError as error:
                self.assertEqual(error.reason, reason)
                return
            self.fail("expected _OpusFramingError(%s)" % reason)

        expect_reason(b"", "empty_packet")
        expect_reason(bytes([0x41, 0x00]), "code1_odd_payload")
        expect_reason(bytes([0x7A, 200, 0, 0, 0]),
                      "frame_length_out_of_range")
        expect_reason(bytes([0x7A, 253]), "frame_length_truncated")
        expect_reason(bytes([0x7B, 0x00]), "frame_count_zero")
        # config 0 = 10 ms (480 samples); M=13 -> 6240 > 5760 cap.
        expect_reason(bytes([0x03, 13]) + b"\x00" * 10,
                      "packet_duration_too_long")

        # The real fixture's first audio packet is a VBR code-3 packet
        # with 6 frames of config 15 (20 ms) -> 5760 samples.
        with open(os.path.join(DATA_DIR, "example.opus"), "rb") as handle:
            stream = BytesIO(handle.read())
        OggPage(stream)  # consume the OpusHead page
        real_packet = None
        while real_packet is None:
            page = OggPage(stream)
            for packet in page.packets:
                if not packet.startswith(b"Opus"):
                    real_packet = packet
                    break
        info = parse_opus_packet(real_packet)
        self.assertEqual(info.frame_count, 6)
        self.assertEqual(info.duration_samples, 5760)
        self.assertTrue(info.vbr)

    # -- CLI / tool entry points --------------------------------------------

    def test_module_main_cli(self):
        data, _ = good_mux()
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "recording.ogg")
            with open(source, "wb") as handle:
                handle.write(data)
            rc = module_main([source, "--outdir", tmp, "--chunk-size", "13"])
            self.assertEqual(rc, 0)
            written = sorted(name for name in os.listdir(tmp)
                             if name.endswith(".opus"))
            self.assertEqual(len(written), 2)

    def test_oggmultisplit_tool(self):
        data, _ = good_mux()
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "show.ogg")
            with open(source, "wb") as handle:
                handle.write(data)
            rc = oggmultisplit.main(
                ["oggmultisplit", source, "--outdir", tmp,
                 "--pattern", "%(base)s-%(serial)d.opus"])
            self.assertEqual(rc, 0)
            names = os.listdir(tmp)
            self.assertIn("show-%d.opus" % SER_A, names)
            self.assertIn("show-%d.opus" % SER_B, names)

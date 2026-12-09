# -*- coding: utf-8 -*-
"""Tests for the sample-accurate FLAC redaction interface.

These tests are intentionally dependency-free: fixtures are small native
FLAC files written with verbatim subframes by the helper below, and output
samples are checked with the same frame-level parser shipped in
``flac_redaction``.  Cross-implementation bit-exactness against libsndfile
was validated separately during development.

Run with either::

    python3 -m unittest tests.test_flac_redaction -v
    pytest tests/test_flac_redaction.py
"""

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from array import array

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import flac_redaction as fr  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal native FLAC writer (16-bit mono/stereo, verbatim subframes)
# ---------------------------------------------------------------------------

def _crc8(data):
    return fr.crc8(data)


def _crc16(data):
    return fr.crc16(data)


def write_verbatim_flac(path, channels_pcm, sample_rate=44100, block_size=1024):
    """Write a standard FLAC with only verbatim subframes.

    ``channels_pcm`` is a list of per-channel integer sequences of equal
    length (signed 16-bit range).  Returns the list of frame
    ``(start_offset, end_offset, sample_start, block_size)``.
    """
    channels = len(channels_pcm)
    total = len(channels_pcm[0])
    assert all(len(c) == total for c in channels_pcm)
    assert channels in (1, 2)

    min_block = block_size if total % block_size == 0 else min(block_size, total % block_size)
    max_block = block_size

    streaminfo = bytearray(34)
    struct.pack_into(">HH", streaminfo, 0, min_block, max_block)
    # min/max frame size left zero (unknown)
    packed = ((sample_rate & 0xFFFFF) << 44
              | ((channels - 1) & 0x07) << 41
              | ((16 - 1) & 0x1F) << 36
              | (total & ((1 << 36) - 1)))
    struct.pack_into(">Q", streaminfo, 10, packed)
    # MD5 left zero (unknown)

    metadata = b"fLaC"
    metadata += bytes([0x80]) + struct.pack(">I", len(streaminfo))[1:]
    metadata += bytes(streaminfo)

    frames = []
    audio = bytearray()
    frame_index = 0
    for sample_start in range(0, total, block_size):
        bs = min(block_size, total - sample_start)
        header = bytearray(b"\xff\xf8")
        if bs in (192, 576, 1152, 2304, 4608):
            code = {192: 1, 576: 2, 1152: 3, 2304: 4, 4608: 5}[bs]
            extra = None
        elif 256 <= bs <= 32768 and (bs & (bs - 1)) == 0:
            code = bs.bit_length() - 1
            extra = None
        elif bs <= 256:
            code, extra = 6, "u8"
        else:
            code, extra = 7, "u16"
        header.append((code << 4) | 0x0)  # rate from STREAMINFO
        header.append(((0 if channels == 1 else 1) << 4) | (4 << 1))
        header += fr.encode_coded_number(frame_index)
        if extra == "u8":
            header.append(bs - 1)
        elif extra == "u16":
            header += struct.pack(">H", bs - 1)
        header.append(_crc8(bytes(header)))

        frame = bytearray(header)
        for c in range(channels):
            frame.append(0x02)  # verbatim subframe header
            segment = list(channels_pcm[c][sample_start:sample_start + bs])
            frame += struct.pack(">%dh" % bs, *segment)
        frame += struct.pack(">H", _crc16(bytes(frame)))

        start = len(metadata) + len(audio)
        audio += frame
        frames.append((start, start + len(frame), sample_start, bs))
        frame_index += 1

    with open(path, "wb") as handle:
        handle.write(metadata + bytes(audio))
    return frames


def decode_with_module(path):
    with open(path, "rb") as handle:
        data = handle.read()
    meta = fr.parse_metadata(data)
    good, diagnostics, gaps = fr.scan_frames(data, meta)
    pcm = [array("h", [0]) * meta.total_samples for _ in range(meta.channels)]
    for frame in good:
        for c in range(meta.channels):
            seg = frame.pcm[c]
            pcm[c][frame.sample_start:frame.sample_start + len(seg)] = seg
    return meta, pcm, diagnostics, gaps, good


def ramp(n, amplitude=12000, phase=0):
    return [(int((i * amplitude) // max(1, n - 1)) - amplitude // 2 + phase)
            for i in range(n)]


class RedactionContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="flac-redact-test-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)

    # -- basic happy path --------------------------------------------------

    def test_mono_mute_ranges_sample_exact(self):
        n = 3000
        src = self.path("mono.flac")
        ch = ramp(n)
        write_verbatim_flac(src, [ch])
        dst = self.path("out.flac")
        intervals = [(10, 11), (500, 1024), (1024, 2048),
                     (2500, 2537), (n - 1, n), (0, 20)]
        result = fr.mute_sample_intervals(src, dst, intervals)
        self.assertEqual(result.total_samples, n)
        self.assertEqual(result.channels, 1)
        self.assertEqual(result.sample_rate, 44100)
        self.assertTrue(os.path.exists(dst))

        meta, pcm, diags, gaps, good = decode_with_module(dst)
        self.assertEqual(diags, [])
        self.assertEqual(len(good), 1)  # output re-chunks short streams to one frame
        muted = fr.normalize_intervals(intervals, n)
        mask = [False] * n
        for a, b in muted:
            for i in range(a, b):
                mask[i] = True
        got = list(pcm[0])
        for i in range(n):
            if mask[i]:
                self.assertEqual(got[i], 0, "sample %d not muted" % i)
            else:
                self.assertEqual(got[i], ch[i], "sample %d changed" % i)

    def test_stereo_overlap_touch_and_within_frame(self):
        n = 4096 + 777
        left = ramp(n, 15000)
        right = [(-v // 2) for v in ramp(n, 9000, 100)]
        src = self.path("st.flac")
        write_verbatim_flac(src, [left, right], block_size=4096)
        dst = self.path("st-out.flac")
        # Overlapping, touching, and a range entirely inside one frame.
        intervals = [(0, 100), (50, 200), (200, 4096), (4100, 4120),
                     (n - 5, n)]
        fr.mute_sample_intervals(src, dst, intervals)
        meta, pcm, diags, _, _ = decode_with_module(dst)
        self.assertEqual(diags, [])
        merged = fr.normalize_intervals(intervals, n)
        mask = [False] * n
        for a, b in merged:
            for i in range(a, b):
                mask[i] = True
        for c, original in enumerate((left, right)):
            got = list(pcm[c])
            for i in range(n):
                if mask[i]:
                    self.assertEqual(got[i], 0, "ch%d sample %d" % (c, i))
                else:
                    self.assertEqual(got[i], original[i],
                                     "ch%d sample %d changed" % (c, i))

    def test_aliases_and_mutagen_method(self):
        n = 2048
        src = self.path("a.flac")
        write_verbatim_flac(src, [ramp(n), ramp(n)])
        for alias in (fr.redact_flac, fr.redact, fr.mute_flac,
                      fr.silence_sample_intervals, fr.apply_mute_intervals):
            dst = self.path("alias-%s.flac" % alias.__name__)
            alias(src, dst, [(10, 20)])
            self.assertTrue(os.path.exists(dst))
        actor = fr.FlacRedactor()
        dst = self.path("class.flac")
        actor.redact(src, dst, [(10, 20)])
        self.assertTrue(os.path.exists(dst))

        import mutagen.flac as mflac
        self.assertTrue(hasattr(mflac, "mute_sample_intervals"))
        mf = mflac.FLAC(src)
        dst = self.path("method.flac")
        mf.mute_intervals(dst, [(10, 20)])
        self.assertTrue(os.path.exists(dst))
        import mutagen.flac_redaction as mfr
        self.assertIs(mfr.mute_sample_intervals, fr.mute_sample_intervals)

    # -- corruption policy -------------------------------------------------

    def _multi_frame_stereo(self, name="rec.flac", n=12000):
        src = self.path(name)
        left = ramp(n, 14000)
        right = ramp(n, 8000, 7)
        frames = write_verbatim_flac(src, [left, right], block_size=4096)
        return src, [left, right], frames

    def test_crc_error_middle_frame_covered_then_preserved(self):
        src, orig, frames = self._multi_frame_stereo()
        # Frame index 1: samples [4096, 8192), byte range frames[1].
        s0, e0, ss, bs = frames[1]
        corrupt = self.path("crc.flac")
        data = bytearray(open(src, "rb").read())
        data[s0 + 37] ^= 0xFF
        open(corrupt, "wb").write(bytes(data))

        report = fr.analyze_flac(corrupt)
        self.assertEqual(report["unverified_sample_ranges"], [(ss, ss + bs)])

        dst = self.path("covered.flac")
        result = fr.mute_sample_intervals(corrupt, dst, [(ss, ss + bs)])
        self.assertEqual(result.total_samples, 12000)
        meta, pcm, diags, _, _ = decode_with_module(dst)
        # Output is freshly encoded and fully valid.
        self.assertEqual(diags, [])
        for c, original in enumerate(orig):
            got = list(pcm[c])
            for i in range(12000):
                if ss <= i < ss + bs:
                    self.assertEqual(got[i], 0)
                else:
                    self.assertEqual(got[i], original[i])

    def test_crc_error_uncovered_refuses_and_is_atomic(self):
        src, _, frames = self._multi_frame_stereo()
        s0, e0, ss, bs = frames[1]
        corrupt = self.path("crc2.flac")
        data = bytearray(open(src, "rb").read())
        data[s0 + 10] ^= 0x01
        open(corrupt, "wb").write(bytes(data))

        existing = self.path("existing.flac")
        sentinel = b"please-keep-me-intact" * 8
        open(existing, "wb").write(sentinel)
        absent = self.path("absent.flac")

        with self.assertRaises(fr.UnverifiableSamplesError) as ctx:
            fr.mute_sample_intervals(corrupt, existing, [(0, 5)])
        err = ctx.exception
        self.assertEqual(err.sample_ranges, [(ss, ss + bs)])
        self.assertTrue(any(a <= s0 < b for a, b in err.byte_ranges),
                        err.byte_ranges)
        self.assertIn(str(s0), str(err))
        self.assertIn("样本区间", str(err))
        self.assertEqual(open(existing, "rb").read(), sentinel)

        with self.assertRaises(fr.UnverifiableSamplesError):
            fr.mute_sample_intervals(corrupt, absent, [(0, 5)])
        self.assertFalse(os.path.exists(absent))
        # The old target is still untouched after the second failed call.
        self.assertEqual(open(existing, "rb").read(), sentinel)

    def test_false_sync_marker_does_not_shift_later_audio(self):
        src, orig, frames = self._multi_frame_stereo(n=16000)
        bad = frames[1]
        later = frames[2]
        s0, e0, ss, bs = bad
        fake = self.path("fake.flac")
        data = bytearray(open(src, "rb").read())
        plant = s0 + 80
        data[plant:plant + 8] = b"\xff\xf9\xaa\xbb\x00\x00\x00\x00"
        data[s0 + 200] ^= 0x5A
        open(fake, "wb").write(bytes(data))

        dst = self.path("fake-out.flac")
        fr.mute_sample_intervals(fake, dst, [(ss, ss + bs)])
        meta, pcm, diags, _, _ = decode_with_module(dst)
        self.assertEqual(diags, [])
        ls, le, lss, lbs = later
        for c, original in enumerate(orig):
            got = list(pcm[c])
            # The frame after the bad region must sit at its original sample
            # position and be sample-exact.
            for i in range(lss, lss + lbs):
                self.assertEqual(got[i], original[i],
                                 "ch%d sample %d moved/changed" % (c, i))

    def test_trailing_truncation_policy(self):
        src, orig, frames = self._multi_frame_stereo(n=12000)
        last = frames[-1]
        ls0, le0, lss, lbs = last
        trunc_at = ls0 + 60  # cut inside the final frame
        truncated = self.path("trunc.flac")
        open(truncated, "wb").write(open(src, "rb").read()[:trunc_at])

        covered = self.path("trunc-covered.flac")
        fr.mute_sample_intervals(truncated, covered, [(lss, 12000)])
        meta, pcm, diags, _, _ = decode_with_module(covered)
        self.assertEqual(meta.total_samples, 12000)
        for c, original in enumerate(orig):
            got = list(pcm[c])
            for i in range(0, lss):
                self.assertEqual(got[i], original[i])
            for i in range(lss, 12000):
                self.assertEqual(got[i], 0)

        refused = self.path("trunc-refused.flac")
        with self.assertRaises(fr.UnverifiableSamplesError) as ctx:
            fr.mute_sample_intervals(truncated, refused, [(0, 3)])
        self.assertEqual(ctx.exception.sample_ranges, [(lss, 12000)])
        self.assertFalse(os.path.exists(refused))

    def test_illegal_subframe_with_valid_crc_is_rejected(self):
        src, orig, frames = self._multi_frame_stereo()
        f0 = frames[0]
        s0, e0, ss, bs = f0
        illegal = self.path("illegal.flac")
        data = bytearray(open(src, "rb").read())
        body_start = s0 + 6  # frame 0 header is exactly 6 bytes
        data[body_start] = 0x04  # reserved subframe type 000010
        crc_pos = e0 - 2
        data[crc_pos:crc_pos + 2] = fr.crc16(bytes(data[s0:crc_pos])).to_bytes(2, "big")
        open(illegal, "wb").write(bytes(data))

        report = fr.analyze_flac(illegal)
        self.assertTrue(
            any("illegal" in d["reason"] for d in report["diagnostics"]),
            report["diagnostics"])

        dst = self.path("illegal-covered.flac")
        fr.mute_sample_intervals(illegal, dst, [(0, 4096)])
        meta, pcm, diags, _, _ = decode_with_module(dst)
        self.assertEqual(diags, [])
        for c, original in enumerate(orig):
            got = list(pcm[c])
            self.assertTrue(all(v == 0 for v in got[:4096]))
            for i in range(4096, 12000):
                self.assertEqual(got[i], original[i])

    def test_same_process_sequential_publishes(self):
        src, _, _ = self._multi_frame_stereo(name="seq-src.flac", n=4096)
        for k in range(3):
            dst = self.path("seq-%d.flac" % k)
            result = fr.mute_sample_intervals(src, dst, [(k * 10, k * 10 + 5)])
            self.assertEqual(result.total_samples, 4096)
            self.assertTrue(os.path.exists(dst))

    # -- input validation --------------------------------------------------

    def test_bad_intervals_raise_value_error(self):
        src = self.path("v.flac")
        write_verbatim_flac(src, [ramp(100)])
        dst = self.path("v-out.flac")
        for bad in ([(10, 5)], [(-1, 10)], [(0, 101)], [(100, 101)], []):
            with self.assertRaises(ValueError):
                fr.mute_sample_intervals(src, dst, bad)
        self.assertFalse(os.path.exists(dst))

    def test_source_equals_target_refused(self):
        src = self.path("same.flac")
        write_verbatim_flac(src, [ramp(100)])
        with self.assertRaises(ValueError):
            fr.mute_sample_intervals(src, src, [(0, 10)])

    def test_non_flac_input(self):
        bad = self.path("notflac.bin")
        open(bad, "wb").write(b"this is not a flac file" * 4)
        with self.assertRaises(fr.InvalidFlacError):
            fr.mute_sample_intervals(bad, self.path("x.flac"), [(0, 1)])

    # -- CLI ---------------------------------------------------------------

    def test_cli_success_and_refusal(self):
        src = self.path("cli.flac")
        write_verbatim_flac(src, [ramp(2048), ramp(2048)])
        dst = self.path("cli-out.flac")
        proc = subprocess.run(
            [sys.executable, os.path.join(_ROOT, "flac_redaction.py"),
             src, dst, "-i", "100:200", "--json"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(os.path.exists(dst))

        corrupt = self.path("cli-corr.flac")
        frames = write_verbatim_flac(corrupt, [ramp(8192), ramp(8192)])
        data = bytearray(open(corrupt, "rb").read())
        s0, e0, ss, bs = frames[1]
        data[s0 + 5] ^= 0xFF
        open(corrupt, "wb").write(bytes(data))
        bad_dst = self.path("cli-bad.flac")
        proc = subprocess.run(
            [sys.executable, os.path.join(_ROOT, "flac_redaction.py"),
             corrupt, bad_dst, "-i", "0:10"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 3)
        self.assertFalse(os.path.exists(bad_dst))
        self.assertIn("样本区间", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)

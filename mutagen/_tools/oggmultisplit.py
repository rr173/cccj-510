# Copyright (C) 2026
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

"""Verify and split a multi-track Ogg Opus multiplex group.

Unlike :mod:`mutagen._tools.moggsplit` (which copies every Ogg page by
serial without validation), this tool feeds the file through
:class:`mutagen.oggopus_multitrack.OggOpusMultiTrackReceiver`, reports
Ogg/Opus verification errors with input positions, and writes one
standalone Ogg Opus file per verified logical stream, named by the
original serial number.
"""

import os
import sys

import mutagen

from mutagen.oggopus_multitrack import OggOpusMultiTrackReceiver
from ._util import SignalHandler, OptionParser


_sig = SignalHandler()


def _split_file(filename, options):
    receiver = OggOpusMultiTrackReceiver()
    with open(filename, "rb") as fileobj:
        while True:
            chunk = fileobj.read(options.chunk_size)
            if not chunk:
                break
            receiver.feed(chunk)
    receiver.finish()

    base = os.path.splitext(os.path.basename(filename))[0]
    outdir = options.outdir or os.path.dirname(os.path.abspath(filename))
    if not os.path.isdir(outdir):
        os.makedirs(outdir, exist_ok=True)

    for index, track in enumerate(receiver.delivered):
        name = options.pattern % {
            "base": base, "serial": track.serial, "index": index}
        if not os.path.isabs(name):
            name = os.path.join(outdir, name)
        track.write(name)
        print("serial=%d channels=%d samples=%d duration=%.3fs -> %s" % (
            track.serial, track.channels, track.valid_samples,
            track.duration, name))

    for error in receiver.errors:
        print("track error: %s" % error, file=sys.stderr)
    if receiver.fatal_error is not None:
        print("recording error: %s" % receiver.fatal_error,
              file=sys.stderr)

    return receiver


def main(argv):
    parser = OptionParser(
        usage="%prog [options] filename.ogg ...",
        description="Verify multi-track Ogg Opus files and extract each "
                    "verified logical stream by serial number.",
        version="Mutagen %s" % ".".join(map(str, mutagen.version)))

    parser.add_option(
        "--outdir", dest="outdir", default=None,
        help="directory for extracted tracks (default: input file's "
             "directory)")
    parser.add_option(
        "--pattern", dest="pattern",
        default="%(base)s-%(serial)d.opus",
        metavar="pattern",
        help="output filename pattern with %%(base)s, %%(serial)d and "
             "%%(index)d (default: %%(base)s-%%(serial)d.opus)")
    parser.add_option(
        "--chunk-size", dest="chunk_size", type="int", default=65536,
        help="feed chunk size in bytes (default: 65536)")

    (options, args) = parser.parse_args(argv[1:])
    if not args:
        raise SystemExit(parser.print_help() or 1)

    exit_code = 0
    for filename in args:
        receiver = _split_file(filename, options)
        if receiver.fatal_error is not None or receiver.errors:
            exit_code = 1
        if not receiver.tracks:
            print("no verified Opus tracks in %s" % filename,
                  file=sys.stderr)
            exit_code = 1
    return exit_code


def entry_point():
    _sig.init()
    return main(sys.argv)

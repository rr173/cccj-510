# Copyright (C) 2026
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

"""Alias module for :mod:`mutagen.oggopus_multitrack`.

The multi-track Ogg Opus streaming receiver lives in
:mod:`mutagen.oggopus_multitrack`; this module re-exports its public
API under the shorter ``mutagen.oggopus_multi`` name.
"""

from mutagen.oggopus_multitrack import __all__ as _canonical_all
from mutagen.oggopus_multitrack import *  # noqa: F401,F403
from mutagen.oggopus_multitrack import MultiTrackOggOpusError

# Mutagen's module-import convention (tests/test___init__.py) expects an
# ``error`` subclass of mutagen.MutagenError on every format module.
error = MultiTrackOggOpusError

__all__ = ["error"] + list(_canonical_all)

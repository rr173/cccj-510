"""Top-level compatibility shim for the SMF seek/query interface.

Canonical implementation: :mod:`mutagen.smf_query` (with the
:class:`mutagen.smf_seek.SMFSeek` alias module).  This allows
``import smf_seek`` when the workspace root is on ``sys.path``.
"""

from mutagen.smf_query import *  # noqa: F401,F403
from mutagen.smf_query import (  # noqa: F401
    SMFScore,
    SMFQuery,
    MidiScore,
    MIDIScore,
    SMFSeeker,
    MidiQuery,
    Score,
    MIDIQuery,
    load_score,
    open_score,
    load,
    error,
    QueryResult,
    StateSnapshot,
    SoundingNote,
    TimedEvent,
    TempoMap,
    ParseIssue,
    UnsupportedReport,
    SMFQueryError,
    SMFParseError,
    SMFUnsupportedChannelMessage,
)

from mutagen.smf_seek import SMFSeek, SeekableSMF, MidiSeek  # noqa: F401

__all__ = [
    "SMFScore", "SMFQuery", "MidiScore", "MIDIScore", "SMFSeeker",
    "MidiQuery", "Score", "MIDIQuery", "SMFSeek", "SeekableSMF", "MidiSeek",
    "load_score", "open_score", "load", "error",
    "QueryResult", "StateSnapshot", "SoundingNote", "TimedEvent", "TempoMap",
    "ParseIssue", "UnsupportedReport",
    "SMFQueryError", "SMFParseError", "SMFUnsupportedChannelMessage",
]

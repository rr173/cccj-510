"""Compatibility alias module for :mod:`mutagen.smf_query`.

The canonical implementation lives in :mod:`mutagen.smf_query`; this module
re-exports its public API under the ``smf_seek`` name as well.
"""

from .smf_query import *  # noqa: F401,F403
from .smf_query import (  # noqa: F401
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

# A seek-oriented alias for the main entry class.
SMFSeek = SMFScore
SeekableSMF = SMFScore
MidiSeek = SMFScore

__all__ = [
    "SMFScore", "SMFQuery", "MidiScore", "MIDIScore", "SMFSeeker",
    "MidiQuery", "Score", "MIDIQuery", "SMFSeek", "SeekableSMF", "MidiSeek",
    "load_score", "open_score", "load", "error",
    "QueryResult", "StateSnapshot", "SoundingNote", "TimedEvent", "TempoMap",
    "ParseIssue", "UnsupportedReport",
    "SMFQueryError", "SMFParseError", "SMFUnsupportedChannelMessage",
]

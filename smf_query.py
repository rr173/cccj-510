"""Top-level compatibility shim for the SMF query interface.

The canonical implementation is :mod:`mutagen.smf_query` (part of the
Mutagen package).  This shim allows ``import smf_query`` when the workspace
root is on ``sys.path`` (the usual pytest / ``python -m`` layout).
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

__all__ = [
    "SMFScore", "SMFQuery", "MidiScore", "MIDIScore", "SMFSeeker",
    "MidiQuery", "Score", "MIDIQuery",
    "load_score", "open_score", "load",
    "QueryResult", "StateSnapshot", "SoundingNote", "TimedEvent", "TempoMap",
    "ParseIssue", "UnsupportedReport",
    "SMFQueryError", "SMFParseError", "SMFUnsupportedChannelMessage",
]

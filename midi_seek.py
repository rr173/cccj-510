"""Top-level compatibility shim for the MIDI seek interface.

Canonical implementation: :mod:`mutagen.smf_query`.  This allows
``import midi_seek`` when the workspace root is on ``sys.path``.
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

MidiSeek = SMFScore
MidiSeeker = SMFScore
SeekableMidi = SMFScore

__all__ = [
    "SMFScore", "SMFQuery", "MidiScore", "MIDIScore", "SMFSeeker",
    "MidiQuery", "Score", "MIDIQuery", "MidiSeek", "MidiSeeker",
    "SeekableMidi",
    "load_score", "open_score", "load", "error",
    "QueryResult", "StateSnapshot", "SoundingNote", "TimedEvent", "TempoMap",
    "ParseIssue", "UnsupportedReport",
    "SMFQueryError", "SMFParseError", "SMFUnsupportedChannelMessage",
]

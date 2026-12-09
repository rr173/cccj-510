"""Top-level compatibility shim: MIDI query interface.

Re-exports the canonical implementation from :mod:`mutagen.smf_query` so
that ``import midi_query`` works with the workspace root on ``sys.path``.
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

MidiFileQuery = SMFScore
SMFQueryInterface = SMFScore

__all__ = [
    "SMFScore", "SMFQuery", "MidiScore", "MIDIScore", "SMFSeeker",
    "MidiQuery", "Score", "MIDIQuery", "MidiFileQuery", "SMFQueryInterface",
    "load_score", "open_score", "load",
    "QueryResult", "StateSnapshot", "SoundingNote", "TimedEvent", "TempoMap",
    "ParseIssue", "UnsupportedReport",
    "SMFQueryError", "SMFParseError", "SMFUnsupportedChannelMessage",
]

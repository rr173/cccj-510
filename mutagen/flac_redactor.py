"""Alias for :mod:`mutagen.flac_redaction` (short class-style name)."""

from .flac_redaction import *  # noqa: F401,F403
from .flac_redaction import (  # noqa: F401
    mute_sample_intervals, redact_flac, redact, mute_flac,
    silence_sample_intervals, apply_mute_intervals, mute_ranges,
    FlacRedactor, analyze_flac, main,
    FlacRedactionError, InvalidFlacError, UnverifiableSamplesError,
    PublishError, RedactionResult,
)

if __name__ == "__main__":
    from .flac_redaction import main as _main
    raise SystemExit(_main())

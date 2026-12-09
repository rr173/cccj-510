"""Mutagen-package entry point for :mod:`flac_redaction`.

The implementation lives in the workspace-root module ``flac_redaction``
(pure standard library).  This shim makes the same API available as
``mutagen.flac_redaction`` regardless of whether the workspace root is on
``sys.path`` explicitly.
"""

from __future__ import annotations

import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_CANONICAL = os.path.join(_ROOT, "flac_redaction.py")

try:  # Normal case: the workspace root is already importable.
    from flac_redaction import *  # type: ignore  # noqa: F401,F403
    from flac_redaction import (  # type: ignore  # noqa: F401
        RedactionResult,
        FlacRedactionError,
        RedactionError,
        FlacMuteError,
        InvalidFlacError,
        FlacFormatError,
        UnverifiableSamplesError,
        FlacVerificationError,
        UnverifiableAudioError,
        CorruptFrameError,
        PublishError,
        Gap,
        FrameReport,
        FlacRedactor,
        mute_sample_intervals,
        redact_flac,
        redact,
        mute_flac,
        silence_sample_intervals,
        apply_mute_intervals,
        mute_ranges,
        analyze_flac,
        main,
        normalize_intervals,
        parse_metadata,
        scan_frames,
    )
except ImportError:  # pragma: no cover - fallback for unusual sys.path setups
    _spec = importlib.util.spec_from_file_location("flac_redaction", _CANONICAL)
    if _spec is None or _spec.loader is None:
        raise
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["flac_redaction"] = _module
    _spec.loader.exec_module(_module)
    globals().update({name: getattr(_module, name) for name in _module.__all__})
    normalize_intervals = _module.normalize_intervals
    parse_metadata = _module.parse_metadata
    scan_frames = _module.scan_frames

__all__ = [
    "RedactionResult", "FlacRedactionError", "RedactionError", "FlacMuteError",
    "InvalidFlacError", "FlacFormatError", "UnverifiableSamplesError",
    "FlacVerificationError", "UnverifiableAudioError", "CorruptFrameError",
    "PublishError", "Gap", "FrameReport", "FlacRedactor",
    "mute_sample_intervals", "redact_flac", "redact", "mute_flac",
    "silence_sample_intervals", "apply_mute_intervals", "mute_ranges",
    "analyze_flac", "main",
]


if __name__ == "__main__":
    from flac_redaction import main as _main
    raise SystemExit(_main())

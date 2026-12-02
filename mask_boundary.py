"""Locate the training marker in the tokenized, rendered prompt."""

import json
import os


def split_index(prompt, offsets, markers=None, occurrence=None):
    """Return the index of the token covering the selected marker's first character."""
    if markers is None:
        raw = os.getenv("BLOCK_BIDI_MARKER", "Question:")
        markers = json.loads(raw) if raw.lstrip().startswith("[") else raw.split("||")
    occurrence = occurrence or os.getenv("BLOCK_BIDI_MARKER_OCCURRENCE", "last")
    if occurrence not in {"first", "last"}:
        raise ValueError("marker occurrence must be first or last")
    if not markers or any(not isinstance(marker, str) or not marker for marker in markers):
        raise ValueError("markers must be non-empty strings")
    find = prompt.find if occurrence == "first" else prompt.rfind
    matches = [position for marker in markers if (position := find(marker)) >= 0]
    if not matches:
        raise ValueError(f"prefix/suffix marker not found: {markers!r}")
    char = min(matches) if occurrence == "first" else max(matches)
    for index, (start, end) in enumerate(offsets):
        if start <= char < end:
            if index == 0:
                raise ValueError("marker leaves an empty prefix")
            return index
    raise ValueError("marker could not be mapped to a token")

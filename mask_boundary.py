"""Apply the training boundary rules to a rendered, unpadded prompt."""

import os

import torch

from reference.mask_boundary import map_char_to_token, split_index as marker_index

# Keep in sync with reference/mask_plugin.py without importing its Swift hooks.
QUESTION_SEP = "\n\nquestion:\n  type: "


def split_index(prompt, content, offsets, ids, tokenizer, *, default="offset"):
    mode = os.getenv("BLOCK_BIDI_BOUNDARY", default).strip().lower()
    if mode == "marker":
        if os.getenv("BLOCK_BIDI_MARKER_OCCURRENCE", "last").lower() not in {"first", "last"}:
            raise ValueError("BLOCK_BIDI_MARKER_OCCURRENCE must be first or last")
        index = marker_index(torch.tensor(ids), tokenizer)
        if index < 0:
            raise ValueError("marker not found; check BLOCK_BIDI_MARKER (V2 uses question:)")
    elif mode == "offset":
        user = content.strip()
        if user.count(QUESTION_SEP) != 1 or prompt.count(user) != 1:
            raise ValueError("offset requires one user content and exactly one V2 question separator")
        char = prompt.index(user) + user.index(QUESTION_SEP) + 2
        index = map_char_to_token(offsets, char, prompt, "question:")
    else:
        raise ValueError("BLOCK_BIDI_BOUNDARY must be offset or marker")
    if not 0 < index < len(ids):
        raise ValueError("boundary requires non-empty prefix and suffix")
    return index

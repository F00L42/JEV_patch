"""Prefix/suffix boundary detection for the block-bidirectional mask.

Torch + tokenizer only -- no swift dependency. Training (``mask_plugin.py``) and
inference (``block_bidi_infer_patch.py``) import THIS module, so the boundary
logic cannot drift between the two.

The boundary is the first token of a marker such as ``Question:``: everything
before it is the prefix block (0), everything from it onward is the suffix
block (1). See ``mask_utils.py`` for the mask itself.
"""

import json
import os

import torch

# Scanned only to make a "not found" error actionable. They are not used for
# splitting unless the user puts them in BLOCK_BIDI_MARKER.
CANDIDATE_MARKERS = (
    'Question:', '问题：', '问题:', '用户问题：', '用户问题:', 'Query:', 'query:',
    'Instruction:', 'Task:', '【问题】', '【任务】', 'Options:', '选项：', '选项:',
    'Reply with', 'Answer with', '请选择', '请判断', '请回答', 'A: ', 'A：',
    'Requested field:', 'Requested field：',
)

_MARKER_VARIANTS_CACHE = {}


def parse_markers():
    """Parse BLOCK_BIDI_MARKER into a list of candidate marker strings.

    Accepts a single marker (``Question:``), a ``||``-separated list
    (``问题：||Question:``), or a JSON list (``["问题：","Question:"]``).
    """
    raw = os.environ.get('BLOCK_BIDI_MARKER', 'Question:').strip()
    if not raw:
        return ['Question:']
    if raw.startswith('['):
        try:
            values = json.loads(raw)
            markers = [str(v) for v in values if str(v)]
            if markers:
                return markers
        except (ValueError, TypeError):
            pass
    markers = [part.strip() for part in raw.split('||') if part.strip()]
    return markers or ['Question:']


def marker_variants(tokenizer):
    """Tokenise every marker with a few common prefixes, most specific first."""
    markers = parse_markers()
    key = (id(tokenizer), tuple(markers))
    if key in _MARKER_VARIANTS_CACHE:
        return _MARKER_VARIANTS_CACHE[key]
    variants = []
    for marker in markers:
        for text in (marker, ' ' + marker, '\n' + marker, '\n\n' + marker, '\t' + marker):
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if ids and ids not in variants:
                variants.append(ids)
    _MARKER_VARIANTS_CACHE[key] = variants
    return variants


def marker_report(decoded):
    """Which known separators actually occur in a sample, with char positions."""
    hits = []
    for marker in CANDIDATE_MARKERS:
        pos = decoded.find(marker)
        if pos >= 0:
            hits.append(f'{marker!r}@{pos}')
    return hits


def find_occurrences(seq, sub):
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return []
    return [i for i in range(n - m + 1) if seq[i:i + m] == sub]


def split_index(input_ids_row, tokenizer):
    """Return the token index where the suffix starts, or -1 if not found."""
    seq = input_ids_row.tolist()
    occurrence = os.environ.get('BLOCK_BIDI_MARKER_OCCURRENCE', 'last').lower()
    first = occurrence == 'first'
    best = -1
    for sub in marker_variants(tokenizer):
        hits = find_occurrences(seq, sub)
        if not hits:
            continue
        idx = hits[0] if first else hits[-1]
        if best < 0 or (idx < best if first else idx > best):
            best = idx
    return best


def build_block_ids(input_ids, pad_mask, tokenizer):
    """Build ``[B, L]`` block ids (0=prefix, 1=suffix) from token ids.

    Right padding only: real tokens must form a prefix of each row. Left padding
    would make ``real_len = pad_mask.sum()`` point at the wrong slice and shift
    every boundary by the pad length.
    """
    b, seq_len = input_ids.shape
    assert (pad_mask.diff(dim=1) <= 0).all(), 'block_bidi: only right padding is supported'
    block_ids = torch.zeros(b, seq_len, dtype=torch.long)
    for i in range(b):
        real_len = int(pad_mask[i].sum().item())
        if real_len == 0:
            continue
        split = split_index(input_ids[i, :real_len], tokenizer)
        if split < 0:
            decoded = tokenizer.decode(input_ids[i, :real_len], skip_special_tokens=False)
            found = marker_report(decoded)
            raise ValueError(
                'block_bidi: could not locate any of the prefix/suffix markers '
                f'{parse_markers()!r} in sample {i}. '
                'Set BLOCK_BIDI_MARKER to the exact text that starts the question-type '
                'instruction (multiple: "A||B" or a JSON list).\n'
                f'Known markers found in this sample: {found or "none"}\n'
                f'Head: {decoded[:300]!r}\n'
                f'Tail: {decoded[-300:]!r}')
        block_ids[i, split:real_len] = 1
    # Padding positions stay 0; pad columns are masked by pad_mask anyway.
    block_ids = block_ids * pad_mask.long()
    return block_ids


def map_char_to_token(offsets, char, text, expected_text):
    """Map a character index to the token whose offset span covers it.

    ``offsets`` is a fast-tokenizer ``offset_mapping`` (char spans). The token
    covering the boundary belongs to the suffix block. A token that straddles
    the boundary is allowed only if the prefix-side part is whitespace; if it
    contains real text the boundary is not on a clean token boundary.
    """
    end = char + len(expected_text)
    if text[char:end] != expected_text:
        raise ValueError(
            f'block_bidi offset: char {char} does not start {expected_text!r}: '
            f'{text[char:end]!r}')
    spans = [(i, s, e) for i, (s, e) in enumerate(offsets) if e > s and s <= char < e]
    if len(spans) != 1:
        raise ValueError(
            f'block_bidi offset: char {char} matched {len(spans)} tokens: {spans[:5]}')
    index, start, _ = spans[0]
    if start < char:
        prefix_part = text[start:char]
        if prefix_part.strip():
            raise ValueError(
                f'block_bidi offset: boundary token {index} contains real prefix '
                f'text {prefix_part!r}; the boundary is not on a clean token boundary')
    return index


def build_block_ids_from_boundary(input_ids, pad_mask, boundaries,
                                  prefix_block_id=0, suffix_block_id=1):
    """Build ``[B, L]`` block ids from precomputed suffix-start token indices.

    ``boundaries[i]`` is the first token of the suffix (question) block for
    sample ``i``. Right padding only, same as :func:`build_block_ids`.
    """
    b, seq_len = input_ids.shape
    if len(boundaries) != b:
        raise ValueError(
            f'block_bidi offset: got {len(boundaries)} boundaries for batch size {b}')
    assert (pad_mask.diff(dim=1) <= 0).all(), 'block_bidi: only right padding is supported'
    block_ids = torch.zeros(b, seq_len, dtype=torch.long, device=input_ids.device)
    for i, boundary in enumerate(boundaries):
        real_len = int(pad_mask[i].sum().item())
        if boundary is None or not 0 < int(boundary) < real_len:
            raise ValueError(
                f'block_bidi offset: sample {i} has invalid boundary {boundary!r}, '
                f'real_len={real_len}')
        block_ids[i, int(boundary):real_len] = suffix_block_id
    block_ids = block_ids * pad_mask.long()
    return block_ids


def apply_answer_block(block_ids, labels, pad_mask, boundaries, answer_block_id=2):
    """Move the labelled answer interval into its own causal block.

    Requires ``0 < question_boundary < answer_start < real_len`` so the question
    interval is non-empty and the answer never starts inside it.
    """
    if labels is None:
        raise ValueError('block_bidi offset: training requires labels')
    b, _ = block_ids.shape
    for i in range(b):
        real_len = int(pad_mask[i].sum().item())
        answer_positions = (labels[i, :real_len] != -100).nonzero(as_tuple=False)
        if answer_positions.numel() == 0:
            raise ValueError(f'block_bidi offset: sample {i} has no supervised answer token')
        start = int(answer_positions[0].item())
        boundary = int(boundaries[i])
        if not (0 < boundary < start < real_len):
            raise ValueError(
                f'block_bidi offset: sample {i} has invalid block geometry: '
                f'question_boundary={boundary}, answer_start={start}, real_len={real_len}')
        block_ids[i, start:real_len] = answer_block_id
    return block_ids


def build_block_ids_with_answer(input_ids, pad_mask, tokenizer, labels=None,
                                answer_block_id=2):
    """Like :func:`build_block_ids`, but put the labelled answer in its own block.

    The answer must be a **causal** block: under the standard shifted CE the
    logits at position ``t-1`` predict token ``t``, so if the answer token is
    visible to ``t-1`` the model can copy it. ``labels != -100`` marks the answer
    (and any assistant prefix/EOS); everything from the first labelled token to
    the end becomes ``answer_block_id``.

    ``labels=None`` (inference, where the prompt has no answer) returns the
    ordinary 2-block ids.
    """
    block_ids = build_block_ids(input_ids, pad_mask, tokenizer)
    if labels is None:
        return block_ids
    b, seq_len = input_ids.shape
    for i in range(b):
        real_len = int(pad_mask[i].sum().item())
        if real_len == 0:
            continue
        answer_positions = (labels[i, :real_len] != -100).nonzero(as_tuple=False)
        if answer_positions.numel() == 0:
            continue
        start = int(answer_positions[0].item())
        if block_ids[i, start] == 0:
            raise ValueError(
                f'block_bidi: first labelled token (index {start}) is in the prefix block; '
                'labels and the prefix/suffix marker disagree. Check the template/marker.')
        block_ids[i, start:real_len] = answer_block_id
    return block_ids

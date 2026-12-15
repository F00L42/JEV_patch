"""ms-swift external plugin that installs a block-bidirectional attention mask.

Wiring
------
This file is loaded via ``--external_plugins mask_plugin.py``. Its import side
effect monkey-patches ``swift.template.Template``:

* ``_encode`` records the question boundary as a token index (offset mode) or
  leaves it to the marker search (marker mode);
* ``_encode_context_list`` maps the question character offset to a token index;
* ``data_collator`` reads the per-sample boundary and builds the 4D mask.

The boundary logic lives in ``mask_boundary.py`` (torch + tokenizer only), so the
same implementation is used by training and by inference. Nothing in ``swift/``
is modified.

Environment variables
---------------------
MASK_MODE
    ``off`` (default)  leave the collator output untouched.
    ``causal``         install an explicit 4D causal mask (ablation control).
    ``block_bidi``     install the block-bidirectional mask.
BLOCK_BIDI_BOUNDARY
    ``marker`` (default) locate the suffix boundary by searching
    ``BLOCK_BIDI_MARKER`` in the token ids.
    ``offset``  compute the question character offset from the SFT prompt and
    map it to a token index with the tokenizer's ``offset_mapping``.
BLOCK_BIDI_MARKER
    Text that marks the start of the suffix in marker mode. Default ``Question:``.
    Multiple markers: ``"A||B"`` or a JSON list.
BLOCK_BIDI_MARKER_OCCURRENCE
    ``last`` (default) or ``first`` occurrence of the marker.
MASK_DTYPE
    ``bf16`` (default), ``fp16`` or ``fp32``. Must match the training dtype.
"""

import os
import threading

import torch

from mask_boundary import (
    CANDIDATE_MARKERS as _CANDIDATE_MARKERS,
    _MARKER_VARIANTS_CACHE,
    apply_answer_block,
    build_block_ids as _build_block_ids,
    build_block_ids_from_boundary,
    build_block_ids_with_answer as _build_block_ids_with_answer,
    map_char_to_token,
    marker_report as _marker_report,
    marker_variants as _marker_variants,
    parse_markers as _parse_markers,
    split_index as _split_index,
)
from mask_utils import block_bidi_mask, causal_mask

_LOGGED = {'done': False}
_CTX = threading.local()

# The v2 SFT prompt writes ``state:\n...\n\nquestion:\n  type: ...``. This full
# structural prefix is what the offset mode keys on; keep it in sync with
# ``train_data/build_sft_v2.py``.
QUESTION_SEP = '\n\nquestion:\n  type: '


def _mask_dtype():
    name = os.environ.get('MASK_DTYPE', 'bf16').lower()
    return {'bf16': torch.bfloat16, 'bfloat16': torch.bfloat16,
            'fp16': torch.float16, 'float16': torch.float16,
            'fp32': torch.float32, 'float32': torch.float32}.get(name, torch.bfloat16)


def _mask_mode():
    """Return the validated mask mode; reject typos instead of silently doing nothing.

    Without this an invalid ``MASK_MODE`` (e.g. ``block_bid``) would fall through
    ``data_collator``'s ``if mode in ('causal', 'block_bidi')`` check and train
    with the default causal attention while appearing to have the mask applied.
    """
    mode = os.environ.get('MASK_MODE', 'off').strip().lower()
    if mode not in {'off', 'causal', 'block_bidi'}:
        raise ValueError(
            f'invalid MASK_MODE={mode!r}; expected "off", "causal" or "block_bidi"')
    return mode


def get_boundary_mode():
    """Return ``marker`` or ``offset``; reject typos instead of silently defaulting."""
    mode = os.environ.get('BLOCK_BIDI_BOUNDARY', 'marker').strip().lower()
    if mode not in {'marker', 'offset'}:
        raise ValueError(
            f'invalid BLOCK_BIDI_BOUNDARY={mode!r}; expected "marker" or "offset"')
    return mode


BOUNDARY_MODE = get_boundary_mode()


def _offset_enabled():
    return _mask_mode() == 'block_bidi' and BOUNDARY_MODE == 'offset'


def _single_user_content(messages):
    users = [m for m in messages if m.get('role') == 'user']
    if len(users) != 1:
        raise ValueError(
            f'block_bidi offset: expected exactly one user message, got {len(users)}')
    content = users[0].get('content')
    if not isinstance(content, str):
        raise ValueError('block_bidi offset: user content must be a string')
    return content.strip()


def _convert(res, tokenizer, mode, boundaries):
    if 'input_ids' not in res or 'attention_mask' not in res:
        return res
    pad_mask = res['attention_mask']
    if pad_mask.dim() != 2:
        # Already 4D (padding_free / packing). This task does not support packing.
        raise ValueError(
            f'block_bidi: attention_mask is already {pad_mask.dim()}D. '
            'Disable --padding_free / --packing for the block-bidi probe.')
    input_ids = res['input_ids']
    if input_ids.dim() != 2 or input_ids.shape != pad_mask.shape:
        return res

    dtype = _mask_dtype()
    if mode == 'causal':
        res['attention_mask'] = causal_mask(pad_mask, dtype=dtype)
    elif mode == 'block_bidi':
        # The answer is a separate causal block (2): under shifted CE the logits
        # at t-1 predict token t, so a bidirectional answer block would leak it.
        labels = res.get('labels')
        if BOUNDARY_MODE == 'offset':
            if boundaries is None or any(b is None for b in boundaries):
                raise ValueError(
                    'block_bidi offset: missing block_boundary in batch; '
                    'refusing to fall back to marker')
            block_ids = build_block_ids_from_boundary(
                input_ids, pad_mask, boundaries)
            block_ids = apply_answer_block(
                block_ids, labels, pad_mask, boundaries)
        else:
            block_ids = _build_block_ids_with_answer(
                input_ids, pad_mask, tokenizer, labels)
        res['attention_mask'] = block_bidi_mask(
            block_ids, pad_mask, dtype=dtype, causal_blocks=(2,))
        if not _LOGGED['done']:
            _LOGGED['done'] = True
            splits = []
            for i in range(block_ids.shape[0]):
                real_len = int(pad_mask[i].sum().item())
                n_prefix = int((block_ids[i, :real_len] == 0).sum().item())
                n_answer = int((block_ids[i, :real_len] == 2).sum().item())
                splits.append(f'prefix={n_prefix} answer={n_answer} total={real_len}')
            print(f'[block_bidi] mask installed (answer block is causal, '
                  f'boundary={BOUNDARY_MODE}); {splits}')
    else:
        raise ValueError(f'block_bidi: unknown MASK_MODE={mode!r}')
    return res


def _install():
    from swift.template import Template

    # Validate before patching anything: an invalid MASK_MODE must fail at import
    # time, not after the collator has already been replaced.
    _mask_mode()

    if getattr(Template, '_block_bidi_patched', False):
        return

    original_encode = Template._encode
    original_context = Template._encode_context_list
    original_collator = Template.data_collator

    def _encode(self, inputs):
        _CTX.pending = False
        _CTX.user_content = None
        _CTX.q_in_user = None
        _CTX.boundary = None

        if _offset_enabled():
            messages = getattr(inputs, 'messages', None)
            if not messages:
                raise ValueError('block_bidi offset: inputs.messages is empty')
            user_content = _single_user_content(messages)
            count = user_content.count(QUESTION_SEP)
            if count != 1:
                raise ValueError(
                    'block_bidi offset: expected exactly one structural separator '
                    f'{QUESTION_SEP!r}, got {count}')
            _CTX.pending = True
            _CTX.user_content = user_content
            _CTX.q_in_user = user_content.index(QUESTION_SEP) + 2

        try:
            encoded = original_encode(self, inputs)
            if _CTX.pending:
                if _CTX.boundary is None:
                    raise ValueError(
                        'block_bidi offset: failed to locate question boundary; '
                        'refusing to fall back to marker')
                encoded['block_boundary'] = _CTX.boundary
            return encoded
        finally:
            _CTX.pending = False
            _CTX.user_content = None
            _CTX.q_in_user = None
            _CTX.boundary = None

    def _encode_context_list(self, context_list, loss_scale_list=None):
        res = original_context(self, context_list, loss_scale_list)

        if not getattr(_CTX, 'pending', False):
            return res
        # Single-round premise: the user content appears in exactly one prompt
        # chunk; once found, later calls (e.g. the EOS suffix) are skipped.
        if _CTX.boundary is not None:
            return res

        if loss_scale_list is None:
            loss_scale_list = [0.0] * len(context_list)

        base_tokens = 0
        expected_prefix_ids = []
        for chunk, loss in zip(context_list, loss_scale_list):
            if isinstance(chunk, str):
                chunk_ids = self.tokenizer(chunk, add_special_tokens=False)['input_ids']
                if loss == 0.0:
                    hits = chunk.count(_CTX.user_content)
                    if hits > 1:
                        raise ValueError(
                            'block_bidi offset: user content appears '
                            f'{hits} times in one prompt chunk')
                    if hits == 1:
                        pos = chunk.index(_CTX.user_content)
                        q_char = pos + _CTX.q_in_user
                        enc = self.tokenizer(
                            chunk, add_special_tokens=False,
                            return_offsets_mapping=True)
                        idx = map_char_to_token(
                            enc['offset_mapping'], q_char, chunk, 'question:')
                        expected_prefix_ids += chunk_ids
                        if res[0][:len(expected_prefix_ids)] != expected_prefix_ids:
                            raise ValueError(
                                'block_bidi offset: re-tokenized prefix does not match '
                                'actual input_ids; base_tokens would be wrong')
                        _CTX.boundary = base_tokens + idx
                        break
                base_tokens += len(chunk_ids)
                expected_prefix_ids += chunk_ids
            else:
                base_tokens += len(chunk)
                expected_prefix_ids += chunk

        if _CTX.boundary is None:
            raise ValueError(
                'block_bidi offset: user content not found in any prompt chunk; '
                'refusing to fall back to marker')
        return res

    def data_collator(self, batch, *, padding_to=None):
        mode = _mask_mode()
        boundaries = None
        if mode == 'block_bidi' and BOUNDARY_MODE == 'offset':
            if self.padding_side != 'right':
                raise ValueError(
                    'block_bidi offset requires right padding, '
                    f'got padding_side={self.padding_side!r}')
            if self.truncation_strategy != 'raise':
                raise ValueError(
                    'block_bidi offset does not support left/right/split truncation; '
                    f'got truncation_strategy={self.truncation_strategy!r}; '
                    'use truncation_strategy=delete')
            boundaries = [b.get('block_boundary') for b in batch]

        res = original_collator(self, batch, padding_to=padding_to)
        if mode in ('causal', 'block_bidi'):
            res = _convert(res, self.tokenizer, mode, boundaries)
        return res

    Template._encode = _encode
    Template._encode_context_list = _encode_context_list
    Template.data_collator = data_collator
    Template._block_bidi_patched = True
    print(f'[block_bidi] patched Template._encode/_encode_context_list/data_collator '
          f'(MASK_MODE={_mask_mode()}, BLOCK_BIDI_BOUNDARY={BOUNDARY_MODE})')


_install()

"""ms-swift external plugin that installs a block-bidirectional attention mask.

Wiring
------
This file is loaded via ``--external_plugins mask_plugin.py``. Its import side
effect monkey-patches ``swift.template.Template.data_collator``: after the
normal collator builds a 2D ``attention_mask``, we locate the prefix/suffix
boundary in ``input_ids``, build ``block_ids``, and replace ``attention_mask``
with a 4D additive mask from ``mask_utils``.

The boundary logic lives in ``mask_boundary.py`` (torch + tokenizer only), so the
same implementation is used by training and by inference
(``block_bidi_infer_patch.py``). Nothing in ``swift/`` is modified.

Environment variables
---------------------
MASK_MODE
    ``off`` (default)  leave the collator output untouched.
    ``causal``         install an explicit 4D causal mask (ablation control).
    ``block_bidi``     install the block-bidirectional mask.
BLOCK_BIDI_MARKER
    Text that marks the start of the suffix. Default ``Question:``. Multiple
    markers: ``"A||B"`` or a JSON list.
BLOCK_BIDI_MARKER_OCCURRENCE
    ``last`` (default) or ``first`` occurrence of the marker.
MASK_DTYPE
    ``bf16`` (default), ``fp16`` or ``fp32``. Must match the training dtype.
"""

import os

import torch

from mask_boundary import (
    CANDIDATE_MARKERS as _CANDIDATE_MARKERS,
    _MARKER_VARIANTS_CACHE,
    build_block_ids as _build_block_ids,
    marker_report as _marker_report,
    marker_variants as _marker_variants,
    parse_markers as _parse_markers,
    split_index as _split_index,
)
from mask_utils import block_bidi_mask, causal_mask

_LOGGED = {'done': False}


def _mask_dtype():
    name = os.environ.get('MASK_DTYPE', 'bf16').lower()
    return {'bf16': torch.bfloat16, 'bfloat16': torch.bfloat16,
            'fp16': torch.float16, 'float16': torch.float16,
            'fp32': torch.float32, 'float32': torch.float32}.get(name, torch.bfloat16)


def _convert(res, tokenizer, mode):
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
        block_ids = _build_block_ids(input_ids, pad_mask, tokenizer)
        res['attention_mask'] = block_bidi_mask(block_ids, pad_mask, dtype=dtype)
        if not _LOGGED['done']:
            _LOGGED['done'] = True
            splits = []
            for i in range(block_ids.shape[0]):
                real_len = int(pad_mask[i].sum().item())
                n_suffix = int(block_ids[i, :real_len].sum().item())
                splits.append(f'{real_len - n_suffix}/{real_len}')
            print(f'[block_bidi] mask installed; prefix/suffix token split = {splits}')
    else:
        raise ValueError(f'block_bidi: unknown MASK_MODE={mode!r}')
    return res


def _install():
    from swift.template import Template

    if getattr(Template, '_block_bidi_patched', False):
        return
    original = Template.data_collator

    def data_collator(self, batch, *, padding_to=None):
        res = original(self, batch, padding_to=padding_to)
        mode = os.environ.get('MASK_MODE', 'off').lower()
        if mode in ('causal', 'block_bidi'):
            res = _convert(res, self.tokenizer, mode)
        return res

    Template.data_collator = data_collator
    Template._block_bidi_patched = True
    print(f'[block_bidi] patched Template.data_collator (MASK_MODE={os.environ.get("MASK_MODE", "off")})')


_install()

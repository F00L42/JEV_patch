"""Block-bidirectional attention masks for hybrid (GDN + full-attention) models.

This module is the SINGLE SOURCE OF TRUTH for the mask construction. Training
(`mask_plugin.py`) and every verification script (`tests/test_mask.py`) must
import from here. Never copy the implementation into a second file -- a drifting
copy is the most common way a mask ablation silently becomes invalid.

Semantics
---------
A sequence is split into exactly two blocks:

    block 0 (prefix) : system prompt + state  (the JSON context)
    block 1 (suffix) : question-type instruction + options + answer slot

Visibility rule for the FULL-ATTENTION layers only:

    token i can see token j  <=>  block(j) <= block(i)

This *replaces* the causal mask; it is not "causal plus extra openings".
Concretely:

    prefix -> prefix : fully visible (bidirectional)
    suffix -> suffix : fully visible (bidirectional)
    suffix -> prefix : fully visible
    prefix -> suffix : fully invisible  (the one causal constraint kept)

The last property is what makes prefix KV cache reusable across different
questions that share the same state.

GDN / linear-attention layers are NOT touched. They keep their own causal
recurrence; the 4D additive mask produced here is ignored by them (see the
development doc for the transformers 5.12.1 verification).
"""

import torch

__all__ = ['block_bidi_mask', 'causal_mask']


def _additive_from_allowed(allowed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Turn a [B, L, L] bool visibility matrix into a [B, 1, L, L] additive mask.

    Visible positions are 0, invisible positions are ``finfo(dtype).min``.
    ``finfo.min`` is used instead of ``-inf`` on purpose: pure ``-inf`` is more
    prone to producing NaN when it propagates through softmax on some backends.
    """
    mask = torch.zeros(allowed.shape[0], 1, allowed.shape[1], allowed.shape[2], dtype=dtype, device=allowed.device)
    return mask.masked_fill(~allowed[:, None], torch.finfo(dtype).min)


def block_bidi_mask(block_ids: torch.Tensor, pad_mask: torch.Tensor,
                    dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Build the block-bidirectional additive attention mask.

    Args:
        block_ids: ``[B, L]`` integer tensor. 0 = prefix, 1 = suffix. Only these
            two values are allowed. Padding positions must be 0.
        pad_mask: ``[B, L]`` tensor. 1 = real token, 0 = padding. Padding
            *columns* are masked out for every query row.
        dtype: dtype of the returned additive mask. Training uses bf16; the
            fp32 self-checks pass ``torch.float32`` so the mask matches the
            model's compute dtype.

    Returns:
        ``[B, 1, L, L]`` additive mask; 0 = visible, ``finfo(dtype).min`` =
        invisible.
    """
    if block_ids.shape != pad_mask.shape:
        raise ValueError(f'block_ids {tuple(block_ids.shape)} and pad_mask {tuple(pad_mask.shape)} must match.')
    if block_ids.dim() != 2:
        raise ValueError(f'block_ids must be [B, L], got {tuple(block_ids.shape)}.')
    if bool(((block_ids != 0) & (block_ids != 1)).any()):
        raise ValueError('block_ids may only contain 0 (prefix) and 1 (suffix).')

    # b(j) <= b(i): key block id (columns) <= query block id (rows).
    # block_ids[:, None, :] is [B, 1, L] (key j); block_ids[:, :, None] is [B, L, 1] (query i).
    allowed = block_ids[:, None, :] <= block_ids[:, :, None]
    # Mask padding columns for every query row.
    allowed = allowed & pad_mask[:, None, :].bool()
    return _additive_from_allowed(allowed, dtype)


def causal_mask(pad_mask: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Build a standard causal additive mask with the same shape/dtype contract.

    Used for the control arm of the ablation and for self-check I2 (the explicit
    4D causal path must reproduce the model's default causal path). Keeping this
    in the same module guarantees both arms differ only in mask content.
    """
    if pad_mask.dim() != 2:
        raise ValueError(f'pad_mask must be [B, L], got {tuple(pad_mask.shape)}.')
    b, seq_len = pad_mask.shape
    device = pad_mask.device
    # j <= i
    allowed = torch.ones(b, seq_len, seq_len, dtype=torch.bool, device=device).tril()
    allowed = allowed & pad_mask[:, None, :].bool()
    return _additive_from_allowed(allowed, dtype)

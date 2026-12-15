"""Native Transformers 5.14.1 mask dispatch for unpadded Qwen and Ministral text."""

import torch

from mask_utils import block_bidi_mask, causal_mask


MODES = ("off", "causal", "block_bidi")


def validate_model(model):
    import transformers

    if transformers.__version__ != "5.14.1":
        raise RuntimeError(f"expected Transformers 5.14.1, got {transformers.__version__}")
    config = model.config.get_text_config()
    if config.model_type == "ministral3":
        if config._attn_implementation != "eager" or config.sliding_window is not None:
            raise ValueError("expected Ministral 3 with eager full attention and no sliding window")
        return
    if (config.model_type != "qwen3_5_text"
            or config._attn_implementation != "eager"
            or set(config.layer_types) != {"full_attention", "linear_attention"}):
        raise ValueError("expected hybrid Qwen3.5/3.6 with eager attention")


def attention_mask(input_ids, mode, dtype, boundary=None):
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("expected one non-empty unpadded sequence")
    if mode == "off":
        return None
    pad_mask = torch.ones_like(input_ids)
    if mode == "causal":
        return causal_mask(pad_mask, dtype)
    if mode != "block_bidi":
        raise ValueError(f"unknown mask mode: {mode!r}")
    if boundary is None or not 0 < boundary < input_ids.shape[1]:
        raise ValueError("block_bidi requires non-empty prefix and suffix")
    blocks = torch.zeros_like(input_ids)
    blocks[:, boundary:] = 1
    return block_bidi_mask(blocks, pad_mask, dtype)

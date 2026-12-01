"""SFT entry point with a ``--mask_mode`` switch.

Usage (single node, 8 NPUs):

    torchrun --nproc_per_node 8 train_mask.py \
        --mask_mode block_bidi \
        --external_plugins /abs/path/mask_plugin.py \
        --attn_impl sdpa \
        ... all the usual swift sft args ...

``--mask_mode`` is consumed here (it is not a swift argument) and translated
into the ``MASK_MODE`` environment variable read by ``mask_plugin.py``. Every
other argument is forwarded to ``swift.pipelines.sft_main`` unchanged.

Values: ``off`` (default), ``causal`` (ablation control), ``block_bidi``.
"""

import os
import sys


def _extract_mask_mode(argv):
    mask_mode = None
    rest = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == '--mask_mode':
            if i + 1 >= len(argv):
                raise SystemExit('--mask_mode requires a value: off|causal|block_bidi')
            mask_mode = argv[i + 1]
            i += 2
            continue
        if arg.startswith('--mask_mode='):
            mask_mode = arg.split('=', 1)[1]
            i += 1
            continue
        rest.append(arg)
        i += 1
    return mask_mode, rest


def main():
    mask_mode, rest = _extract_mask_mode(sys.argv[1:])
    if mask_mode is not None:
        os.environ['MASK_MODE'] = mask_mode
    # Keep sys.argv consistent for any downstream code that reads it directly.
    sys.argv = [sys.argv[0]] + rest

    from swift.pipelines import sft_main
    sft_main(rest)


if __name__ == '__main__':
    main()

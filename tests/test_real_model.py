"""V1 on the actual Transformers architecture, optionally with an installed checkpoint."""

import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import transformers

from batch_decisions import load_model
from block_bidi_infer_patch import attention_mask, validate_model


class RealModelTest(unittest.TestCase):
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_ministral_text_weights(self, tokenizer):
        from safetensors.torch import save_file

        config = transformers.Ministral3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, tie_word_embeddings=True,
        )
        original = transformers.Ministral3ForCausalLM(config)
        for prefix in ("", "language_model.model.", "model.language_model."):
            with self.subTest(prefix=prefix), TemporaryDirectory() as folder:
                if prefix:
                    transformers.Mistral3Config(text_config=config).save_pretrained(folder)
                    weights = {prefix + key: value for key, value in original.model.state_dict().items()}
                    save_file(weights, str(Path(folder) / "model.safetensors"))
                else:
                    original.save_pretrained(folder)
                loaded, _ = load_model(SimpleNamespace(model=folder, device="cpu", dtype="float32", tokenizer=None))
                self.assertIsInstance(loaded, transformers.Ministral3ForCausalLM)
                torch.testing.assert_close(loaded.state_dict(), original.state_dict(), atol=0, rtol=0)

    def test_ministral_mask_dispatch(self):
        torch.manual_seed(21)
        config = transformers.Ministral3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, attn_implementation="eager",
        )
        self.check_dispatch(transformers.Ministral3ForCausalLM(config).eval())

    def test_native_mask_dispatch(self):
        torch.manual_seed(21)
        checkpoint = os.getenv("DECISIONS_TEST_MODEL")
        if checkpoint:
            model, _ = load_model(SimpleNamespace(
                model=checkpoint, device=os.getenv("DECISIONS_TEST_DEVICE", "cpu"),
                dtype="auto", tokenizer=os.getenv("DECISIONS_TEST_TOKENIZER"),
            ))
        else:
            config = transformers.Qwen3_5TextConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"],
                attn_implementation="eager",
            )
            model = transformers.Qwen3_5ForCausalLM(config).eval()
        self.check_dispatch(model)

    def check_dispatch(self, model):
        validate_model(model)
        text = model.model.language_model if model.config.model_type == "qwen3_5" else model.model
        gdn = None
        if text.config.model_type == "ministral3":
            full = text.layers[0].self_attn
        else:
            layers = list(zip(text.config.layer_types, text.layers))
            full = next(layer.self_attn for kind, layer in layers if kind == "full_attention")
            gdn = next(layer.linear_attn for kind, layer in layers if kind == "linear_attention")
        observed = {}

        def full_hook(module, args, kwargs, result):
            observed["full_mask"] = kwargs["attention_mask"]
            observed["full_probs"] = result[1]

        def gdn_hook(module, args, kwargs, result):
            observed["gdn_mask"] = kwargs["attention_mask"]
            observed["gdn_output"] = result

        with ExitStack() as hooks, torch.inference_mode():
            hooks.enter_context(full.register_forward_hook(full_hook, with_kwargs=True))
            if gdn is not None:
                hooks.enter_context(gdn.register_forward_hook(gdn_hook, with_kwargs=True))
            weight = model.get_input_embeddings().weight
            ids = torch.tensor([[1, 2, 3, 4, 5, 6]], device=weight.device)
            altered = ids.clone()
            altered[:, 4:] = torch.tensor([7, 8], device=weight.device)

            def run(tokens, mode):
                mask = attention_mask(tokens, mode, weight.dtype, boundary=3)
                out = model(input_ids=tokens, attention_mask=mask, use_cache=False,
                            output_hidden_states=True)
                if mask is not None:
                    self.assertIs(observed["full_mask"], mask)
                if gdn is not None:
                    self.assertIsNone(observed["gdn_mask"])
                return out

            native = run(ids, "off")
            causal = run(ids, "causal")
            self.assertTrue((observed["full_probs"][0, :, 0, 1] == 0).all())
            tolerance = 1e-5 if weight.dtype == torch.float32 else 2e-2
            torch.testing.assert_close(native.logits, causal.logits, atol=tolerance, rtol=tolerance)
            bidi = run(ids, "block_bidi")
            gdn_before = observed.get("gdn_output")
            probs = observed["full_probs"]
            self.assertTrue((probs[0, :, 0, 1] > 0).all())
            self.assertTrue((probs[0, :, 3, 4] > 0).all())
            self.assertTrue((probs[0, :, 3, 0] > 0).all())
            self.assertTrue((probs[0, :, 0, 3:] == 0).all())
            changed = run(altered, "block_bidi")
            if gdn is not None and layers[0][0] == "linear_attention":
                torch.testing.assert_close(gdn_before[:, :4], observed["gdn_output"][:, :4],
                                           atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(bidi.hidden_states[-1][:, :3], changed.hidden_states[-1][:, :3],
                                       atol=tolerance, rtol=tolerance)


if __name__ == "__main__":
    unittest.main()

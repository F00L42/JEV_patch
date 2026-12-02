import math
import unittest

import torch

from batch_decisions import readout
from block_bidi_infer_patch import attention_mask
from mask_boundary import split_index


class MaskTest(unittest.TestCase):
    def test_boundary_and_visibility(self):
        prompt = "Question: old\nQuestion: new"
        offsets = [(i, i + 1) for i in range(len(prompt))]
        self.assertEqual(split_index(prompt, offsets, ["Question:"], "last"), 14)
        self.assertEqual(split_index("x" + prompt, [(i, i + 1) for i in range(len(prompt) + 1)],
                                     ["Question:"], "first"), 1)
        with self.assertRaisesRegex(ValueError, "not found"):
            split_index(prompt, offsets, ["missing"], "last")
        ids = torch.arange(4)[None, :]
        mask = attention_mask(ids, "block_bidi", torch.float32, 2)
        self.assertEqual(mask.shape, (1, 1, 4, 4))
        self.assertEqual((mask[0, 0] == 0).tolist(), [
            [True, True, False, False], [True, True, False, False],
            [True, True, True, True], [True, True, True, True],
        ])
        with self.assertRaisesRegex(ValueError, "boundary|prefix"):
            attention_mask(ids, "block_bidi", torch.float32)

    def test_readout(self):
        logits = torch.tensor([math.log(2), 0.0, math.log(3)], dtype=torch.float32)
        vocab_logits = torch.cat((logits, torch.tensor([2.7, -4])))
        keys = ["0", "1", "2"]
        choice = readout("choice", keys, logits)
        self.assertEqual(choice["choice"], "2")
        self.assertAlmostEqual(sum(choice["probabilities"].values()), 1)
        self.assertAlmostEqual(choice["confidence"], 0.25)
        vllm_probs = vocab_logits.log_softmax(dim=0)[:3].softmax(dim=0)
        torch.testing.assert_close(torch.tensor(list(choice["probabilities"].values())), vllm_probs)
        self.assertAlmostEqual(readout("score", keys, logits)["score"], 7 / 6, places=6)
        self.assertEqual(readout("score", keys, torch.zeros(3))["confidence"], 0.0)
        self.assertEqual(readout("noul", ["yes", "no"], torch.zeros(2))["noul"], 0.5)
        self.assertEqual(readout("choice", ["only"], logits[:1])["confidence"], 1)


if __name__ == "__main__":
    unittest.main()

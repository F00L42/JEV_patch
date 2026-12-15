import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch

from batch_decisions import prepare, readout, render, requests
from block_bidi_infer_patch import attention_mask
from mask_boundary import split_index


class MaskTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("DECISIONS_MINISTRAL_TOKENIZER"), "set DECISIONS_MINISTRAL_TOKENIZER")
    def test_ministral_training_prefix(self):
        self.check_prefix(os.environ["DECISIONS_MINISTRAL_TOKENIZER"], ministral=True)

    @unittest.skipUnless(os.getenv("DECISIONS_TEST_TOKENIZER"), "set DECISIONS_TEST_TOKENIZER")
    def test_training_prefix(self):
        self.check_prefix(os.environ["DECISIONS_TEST_TOKENIZER"], ministral=False)

    @patch.dict(os.environ, BLOCK_BIDI_BOUNDARY="offset", BLOCK_BIDI_MARKER="question:",
                BLOCK_BIDI_MARKER_OCCURRENCE="last")
    def check_prefix(self, path, ministral):
        from transformers import AutoTokenizer

        kwargs = {"fix_mistral_regex": True} if ministral else {}
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, **kwargs)
        root = Path(__file__).resolve().parents[1]
        for path in (root / "reference/sample.json", root / "test_cases.jsonl"):
            for _, qid, request in requests(path.read_text(encoding="utf-8").splitlines()):
                with self.subTest(path=path.name, qid=qid):
                    content, system, _, _, labels, gold = prepare(request, qid)
                    prompt, ids, offsets, candidates = render(tokenizer, content, labels, system, ministral=ministral)
                    full = tokenizer.apply_chat_template(
                        request["messages"], enable_thinking=False, add_generation_prompt=False,
                        tokenize=True, return_dict=False,
                    )
                    self.assertEqual(full[:len(ids)], ids)
                    self.assertEqual(full[len(ids)], candidates[labels.index(gold)])
                    index = split_index(prompt, content, offsets, ids, tokenizer)
                    self.assertTrue(tokenizer.decode(ids[index:]).startswith("question:"))
                    # Ministral merges the colon with the following newline.
                    marker = json.dumps(["question:\n"]) if ministral else "question:"
                    with patch.dict(os.environ, BLOCK_BIDI_BOUNDARY="marker", BLOCK_BIDI_MARKER=marker):
                        self.assertEqual(split_index(prompt, content, offsets, ids, tokenizer), index)

    @patch.dict(os.environ, BLOCK_BIDI_BOUNDARY="offset")
    def test_sample(self):
        sample = (Path(__file__).resolve().parents[1] / "reference/sample.json").read_text(encoding="utf-8")
        _, qid, request = next(requests([sample]))
        content, system, kind, keys, labels, gold = prepare(request, qid)
        self.assertEqual(content, request["messages"][0]["content"])
        self.assertEqual((system, kind, keys, labels, gold), (None, "choice", list("ABCD"), list("ABCD"), "B"))
        request["messages"].pop()
        self.assertEqual(prepare(request, qid), (content, system, kind, keys, labels, None))
        prompt = "question: system\n" + content + "\nassistant"
        offsets = [(i, i + 1) for i in range(len(prompt))]
        index = split_index(prompt, content, offsets, range(len(prompt)), None)
        self.assertEqual(index, prompt.rindex("question:"))
        with self.assertRaisesRegex(ValueError, "separator"):
            split_index(prompt, content + content, offsets, [], None)
        with self.assertRaisesRegex(ValueError, "clean token"):
            split_index(prompt, content, [(0, index + 1)], [1], None)
        request["messages"][0]["content"] = content.replace("    B:", "    A:")
        with self.assertRaisesRegex(ValueError, "criteria"):
            prepare(request, qid)

    def test_api_matches_sample(self):
        sample = (Path(__file__).resolve().parents[1] / "reference/sample.json").read_text(encoding="utf-8")
        content = json.loads(sample)["messages"][0]["content"]
        state, question = content.split("\n\nquestion:")
        criteria = dict(line[7:].split(": ", 1) for line in question.split("\n  criteria:\n")[1].splitlines())
        spec = dict(type="choice", instructions=question.splitlines()[3].strip(), criteria=criteria)
        request = dict(state=json.loads(state[7:]), questions={"esci": spec}, expected={"esci": "Substitute"})
        user, _, _, keys, labels, gold = prepare(request, "esci")
        self.assertEqual(user, content)
        self.assertEqual(labels[keys.index(gold)], "B")

    @patch.dict(os.environ, BLOCK_BIDI_BOUNDARY="marker", BLOCK_BIDI_MARKER="Question:",
                BLOCK_BIDI_MARKER_OCCURRENCE="last")
    def test_marker(self):
        def tokenizer(text, **kwargs):
            return SimpleNamespace(input_ids=list(map(ord, text)))

        prompt = "xQuestion: old\nQuestion: new"
        args = (prompt, prompt, [], tokenizer(prompt).input_ids, tokenizer)
        self.assertEqual(split_index(*args), 15)
        os.environ["BLOCK_BIDI_MARKER_OCCURRENCE"] = "first"
        self.assertEqual(split_index(*args), 1)
        os.environ["BLOCK_BIDI_MARKER"] = "missing"
        with self.assertRaisesRegex(ValueError, "not found"):
            split_index(*args)

    def test_visibility(self):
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

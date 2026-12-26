import tempfile
from pathlib import Path
import unittest

import torch

from llm_alignment.baseline import load_model, loss, run
from llm_alignment.data import EOS, PAD, Example, encode, decode, instruction_batch, instruction_splits
from llm_alignment.model import Decoder, ModelConfig


class FoundationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_utf8_roundtrip(self):
        self.assertEqual(decode(encode("hello café")), "hello café")

    def test_disjoint_deterministic_splits(self):
        splits = instruction_splits()
        self.assertEqual(splits, instruction_splits())
        sets = [{x.instruction for x in v} for v in splits.values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(sum(map(len, sets)), 180)

    def test_response_mask_and_eos(self):
        ex = Example("Add 1 to 4.", "5", "addition")
        x, y = instruction_batch([ex], 64)
        self.assertEqual(y[y != -100].tolist(), encode("5") + [EOS])
        self.assertTrue(torch.all(y[x == PAD] == -100))
        with self.assertRaises(ValueError):
            instruction_batch([ex], 5)

    def test_causal_attention(self):
        torch.manual_seed(7)
        model = Decoder(ModelConfig(width=16, layers=1))
        a = torch.tensor([[1, 2, 3, 4]])
        b = torch.tensor([[1, 2, 7, 8]])
        torch.testing.assert_close(model(a)[:, :2], model(b)[:, :2])

    def test_masked_loss_ignores_prompt(self):
        logits = torch.zeros(1, 3, 259)
        targets = torch.tensor([[-100, 8, 9]])
        expected = loss(logits, targets)
        logits[0, 0, 3] = 100
        torch.testing.assert_close(loss(logits, targets), expected)

    def test_training_and_checkpoint(self):
        cfg = ModelConfig(width=16, layers=1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            a = run(cfg, steps=12, batch=2, checkpoint=path)
            b = run(cfg, steps=12, batch=2)
            self.assertEqual(a["metrics"]["training_loss"], b["metrics"]["training_loss"])
            self.assertLess(a["metrics"]["final_validation_nll"], a["metrics"]["initial_validation_nll"])
            model = load_model(path)
            self.assertEqual(model.cfg, cfg)
            self.assertEqual(model(torch.tensor([[1, 2]])).shape, (1, 2, 259))


if __name__ == "__main__":
    unittest.main()

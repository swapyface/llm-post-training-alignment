import copy
from pathlib import Path
import tempfile
import unittest

import torch

from llm_alignment.data import instruction_splits, instruction_batch
from llm_alignment.baseline import loss
from llm_alignment.lora import attach_lora, fingerprint, save_adapter, load_adapter, merge_lora
from llm_alignment.model import Decoder, ModelConfig
from llm_alignment.sft import compare


class SFTTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.base = Decoder(ModelConfig(width=16, layers=1))

    def test_initial_identity_and_frozen_base(self):
        base = copy.deepcopy(self.base)
        x, y = instruction_batch(instruction_splits()["train"][:2], 64)
        expected = base(x)
        model = attach_lora(base, 4, 8)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        loss(model(x), y).backward()
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, name.endswith((".a", ".b")))
            self.assertEqual(p.grad is not None, p.requires_grad)

    def test_adapter_merge_reload_and_fingerprint(self):
        base = copy.deepcopy(self.base)
        model = attach_lora(copy.deepcopy(base), 4, 8)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(".b"):
                    p.normal_(std=0.01)
        x = torch.tensor([[1, 2, 3]])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "adapter.pt"
            save_adapter(model, path)
            restored = load_adapter(copy.deepcopy(base), path)
            torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
            torch.testing.assert_close(merge_lora(restored)(x), model(x), rtol=1e-4, atol=2e-6)
            with torch.no_grad():
                base.token.weight[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_adapter(base, path)

    def test_bad_rank_does_not_mutate_base(self):
        before = fingerprint(self.base)
        with self.assertRaises(ValueError):
            attach_lora(self.base, 100, 16)
        self.assertEqual(before, fingerprint(self.base))
        self.assertTrue(all(p.requires_grad for p in self.base.parameters()))

    def test_matched_training_and_payload(self):
        report = compare(self.base, steps=4, batch=2, rank=2, alpha=4, eval_every=2)
        full, lora = report["variants"]["full"], report["variants"]["lora"]
        self.assertLess(lora["trainable_parameters"], full["trainable_parameters"])
        self.assertLess(lora["persistent_tensors"]["optimizer_tensor_bytes"],
                        full["persistent_tensors"]["optimizer_tensor_bytes"])
        self.assertTrue(report["checks"]["adapter_reload_exact"])
        self.assertTrue(report["checks"]["base_unchanged"])


if __name__ == "__main__":
    unittest.main()

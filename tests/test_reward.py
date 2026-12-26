import tempfile
from pathlib import Path
import unittest

import torch

from llm_alignment.data import EOS, instruction_splits
from llm_alignment.lora import fingerprint
from llm_alignment.model import Decoder, ModelConfig
from llm_alignment.preferences import completion_batch, dataset_hash, preference_splits
from llm_alignment.reward import RewardModel, evaluate, load_reward, ranking_loss, run, score_pairs


class RewardTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.source = Decoder(ModelConfig(width=16, layers=1))

    def test_preferences_deterministic_and_grouped(self):
        data, instructions = preference_splits(), instruction_splits()
        for split, pairs in data.items():
            gold = {ex.instruction: ex.response for ex in instructions[split]}
            self.assertEqual(len(pairs), 2*len(gold))
            self.assertEqual(dataset_hash(pairs), dataset_hash(preference_splits()[split]))
            self.assertEqual({p.instruction for p in pairs}, set(gold))
            self.assertEqual(len({(p.instruction,p.rejected) for p in pairs}), len(pairs))
            for p in pairs:
                self.assertEqual(p.chosen, gold[p.instruction])
                self.assertNotEqual(p.chosen, p.rejected)
                self.assertEqual(len(p.chosen), len(p.rejected))
                if p.task == "addition":
                    self.assertTrue(p.rejected.isdigit())
                    self.assertEqual(str(int(p.rejected)), p.rejected)
                if p.corruption == "one_character":
                    self.assertEqual(sum(a!=b for a,b in zip(p.chosen,p.rejected)), 1)
        groups = [{p.instruction for p in pairs} for pairs in data.values()]
        self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))

    def test_rank_loss_direction_and_stability(self):
        a = torch.tensor([2.], requires_grad=True)
        b = torch.tensor([-1.], requires_grad=True)
        loss = ranking_loss(a,b)
        self.assertLess(loss.item(), ranking_loss(b,a).item())
        loss.backward()
        self.assertLess(a.grad.item(), 0)
        self.assertGreater(b.grad.item(), 0)
        self.assertTrue(torch.isfinite(ranking_loss(torch.tensor([-1000.]), torch.tensor([1000.]))))

    def test_eos_pooling_is_padding_invariant(self):
        model = RewardModel(self.source).eval()
        x, end = completion_batch(["Prompt: "], ["good"], 32)
        y, end2 = completion_batch(["Prompt: "], ["good"], 64)
        self.assertEqual(x[0,end[0]].item(), EOS)
        torch.testing.assert_close(model(x,end), model(y,end2), rtol=1e-5, atol=1e-6)
        with self.assertRaises(ValueError):
            model(x, end-1)
        with self.assertRaises(ValueError):
            completion_batch(["a"*64], ["b"], 64)

    def test_source_integrity_checkpoint_and_metrics(self):
        before = fingerprint(self.source)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"reward.pt"
            report = run(self.source, steps=4, batch=4, eval_every=2, checkpoint=path)
            self.assertTrue(report["checks"]["checkpoint_reload_exact"])
            self.assertEqual(fingerprint(self.source), before)
            model = load_reward(path)
            pairs = preference_splits()["test"]
            metrics = evaluate(model, pairs)
            self.assertAlmostEqual(metrics["pairwise_nll"], report["test"]["pairwise_nll"])
            self.assertEqual(metrics["pairs"], 54)
            self.assertEqual(sum(v["pairs"] for v in metrics["by_task"].values()), 54)
            self.assertEqual(sum(v["pairs"] for v in metrics["by_corruption"].values()), 54)
            a,b = score_pairs(model,pairs[:2])
            self.assertEqual(a.shape,b.shape)
            self.assertEqual(a.shape,(2,))

    def test_ties_and_chance(self):
        model = RewardModel(self.source)
        with torch.no_grad():
            model.head.weight.zero_()
        metrics = evaluate(model, preference_splits()["test"])
        self.assertEqual(metrics["accuracy"], .5)
        self.assertEqual(metrics["ties"], 54)
        self.assertAlmostEqual(metrics["pairwise_nll"], .693147, places=6)


if __name__ == "__main__":
    unittest.main()

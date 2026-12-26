import math
import tempfile
from pathlib import Path
import unittest

import torch

from llm_alignment.data import EOS
from llm_alignment.dpo import (dpo_loss, evaluate, frozen_reference, preference_batch,
                              reference_scores, run, sequence_logps, teacher_forced_kl)
from llm_alignment.lora import fingerprint
from llm_alignment.model import Decoder, ModelConfig
from llm_alignment.preferences import preference_splits


class DPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.source=Decoder(ModelConfig(width=16,layers=1))

    def test_response_mask_and_sum(self):
        logits=torch.zeros(1,4,259,requires_grad=True)
        labels=torch.tensor([[-100,42,EOS,-100]])
        result=sequence_logps(logits,labels)
        self.assertAlmostEqual(result.item(),-2*math.log(259),places=5)
        result.sum().backward()
        self.assertEqual(logits.grad[0,0].abs().sum().item(),0)
        self.assertEqual(logits.grad[0,3].abs().sum().item(),0)
        self.assertGreater(logits.grad[0,2].abs().sum().item(),0)
        with self.assertRaises(ValueError):
            sequence_logps(logits,torch.full_like(labels,-100))

    def test_loss_reference_invariant_and_gradients(self):
        c=torch.tensor([-2.],requires_grad=True)
        r=torch.tensor([-3.],requires_grad=True)
        rc=torch.tensor([-2.],requires_grad=True)
        rr=torch.tensor([-3.],requires_grad=True)
        loss=dpo_loss(c,r,rc,rr,.1)
        self.assertAlmostEqual(loss.item(),math.log(2),places=6)
        loss.backward()
        self.assertLess(c.grad.item(),0)
        self.assertGreater(r.grad.item(),0)
        self.assertIsNone(rc.grad)
        self.assertIsNone(rr.grad)
        self.assertLess(dpo_loss(c+10,r,rc,rr,.1).item(),loss.item())
        self.assertTrue(torch.isfinite(dpo_loss(c-1e4,r,rc,rr,1.)))
        with self.assertRaises(ValueError):
            dpo_loss(c,r,rc,rr,0.)

    def test_reference_cache_order_and_frozen(self):
        reference=frozen_reference(self.source)
        self.assertTrue(all(not p.requires_grad for p in reference.parameters()))
        pairs=preference_splits()["train"][:7]
        cached=reference_scores(reference,pairs,batch=3)
        self.assertEqual(cached.shape,(7,2))
        x,y=preference_batch(pairs,reference.cfg.context)
        c,r=sequence_logps(reference(x),y).chunk(2)
        torch.testing.assert_close(cached,torch.stack([c,r],dim=1),rtol=1e-5,atol=1e-6)
        self.assertFalse(cached.requires_grad)

    def test_teacher_forced_kl_direction_and_mask(self):
        p=torch.tensor([[[2.,0.],[0.,3.]]])
        q=torch.tensor([[[0.,0.],[3.,0.]]])
        labels=torch.tensor([[-100,1]])
        k,n=teacher_forced_kl(p,q,labels)
        expected=(p[0,1].softmax(-1)*(p[0,1].log_softmax(-1)-q[0,1].log_softmax(-1))).sum()
        torch.testing.assert_close(k,expected)
        self.assertEqual(n.item(),1)
        k,_=teacher_forced_kl(p,p,labels)
        self.assertEqual(k.item(),0.)

    def test_initial_reference_metrics(self):
        ref=frozen_reference(self.source)
        metrics=evaluate(ref,ref,preference_splits()["validation"],.1)
        self.assertAlmostEqual(metrics["dpo_loss"],math.log(2),places=6)
        self.assertEqual(metrics["implicit_reward_accuracy"],.5)
        self.assertEqual(metrics["teacher_forced_kl_per_token"],0.)

    def test_pipeline_source_integrity_and_reload(self):
        before=fingerprint(self.source)
        with tempfile.TemporaryDirectory() as d:
            report=run(self.source,steps=4,batch=4,eval_every=2,checkpoint=Path(d)/"dpo.pt")
        self.assertEqual(fingerprint(self.source),before)
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["reference_cache_bytes"],252*2*4)
        self.assertEqual(report["dpo_test"]["pairs"],54)
        self.assertEqual(report["dpo_instructions"]["examples"],27)
        self.assertGreaterEqual(report["dpo_test"]["teacher_forced_kl_per_token"],0.)


if __name__=="__main__":
    unittest.main()

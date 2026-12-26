import copy
import tempfile
from pathlib import Path
import unittest

import torch

from llm_alignment.data import instruction_splits
from llm_alignment.grpo import collect, compare, completion_mean, group_advantages, grpo_terms, run, update
from llm_alignment.lora import fingerprint
from llm_alignment.model import Decoder, ModelConfig
from llm_alignment.ppo import run as run_ppo
from llm_alignment.reward import RewardModel
from llm_alignment.rollout import action_logps


class GRPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.source=Decoder(ModelConfig(width=16,layers=1))

    def test_group_normalization_and_constant_groups(self):
        rewards=torch.tensor([1.,3.,10.,14.,5.,5.],requires_grad=True)
        adv=group_advantages(rewards,2)
        torch.testing.assert_close(adv,torch.tensor([-1.,1.,-1.,1.,0.,0.]))
        self.assertFalse(adv.requires_grad)
        for size in (1,4):
            with self.assertRaises(ValueError):
                group_advantages(rewards,size)

    def test_completion_weighting_and_mask(self):
        mask=torch.tensor([[True,False,False],[True,True,True]])
        vals=torch.tensor([[2.,100.,100.],[4.,4.,4.]])
        self.assertEqual(completion_mean(vals,mask).item(),3.)
        with self.assertRaises(ValueError):
            completion_mean(vals,torch.zeros_like(mask))

    def test_clipping_kl_and_gradient(self):
        old=torch.zeros(2,2,requires_grad=True)
        ref=torch.zeros(2,2,requires_grad=True)
        new=torch.tensor([[1.5,1.],[.5,1.]]).log().requires_grad_()
        mask=torch.tensor([[True,False],[True,False]])
        adv=torch.tensor([1.,-1.])
        loss,kl,_=grpo_terms(new,old,ref,adv,mask,.2)
        self.assertAlmostEqual(loss.item(),-.2,places=6)
        self.assertGreater(kl.item(),0.)
        loss.backward()
        torch.testing.assert_close(new.grad,torch.zeros_like(new))
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        _,zero,_=grpo_terms(old,old,old,adv,mask,.2)
        self.assertEqual(zero.item(),0.)

    def test_group_rollout_and_update(self):
        policy=copy.deepcopy(self.source)
        ref=copy.deepcopy(self.source).requires_grad_(False)
        before=fingerprint(ref)
        rollout,metrics=collect(policy,ref,instruction_splits()["train"][:2],3,
                                torch.Generator().manual_seed(5),4)
        x,y,mask,old,ref_logp,adv=rollout
        self.assertEqual(x.shape[0],6)
        self.assertEqual(adv.shape,(6,))
        torch.testing.assert_close(adv.reshape(2,3).mean(1),torch.zeros(2),atol=1e-6,rtol=0)
        with torch.no_grad():
            now=action_logps(policy(x)).gather(-1,y.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(now[mask],old[mask],rtol=0,atol=0)
        self.assertAlmostEqual(metrics["sampled_log_ratio_per_token"],0.,places=6)
        update(policy,torch.optim.AdamW(policy.parameters(),lr=.001),rollout,.2,.05,.01,2)
        self.assertEqual(fingerprint(ref),before)
        self.assertNotEqual(fingerprint(policy),before)

    def test_checkpoint_and_critic_free_memory(self):
        before=fingerprint(self.source)
        with tempfile.TemporaryDirectory() as d:
            report=run(self.source,iterations=2,groups=2,group_size=2,epochs=1,max_new=4,
                       eval_every=1,checkpoint=Path(d)/"grpo.pt")
        self.assertEqual(fingerprint(self.source),before)
        self.assertTrue(report["checks"]["checkpoint_reload_exact"])
        self.assertTrue(report["checks"]["final_policy_changed"])
        self.assertEqual(report["trainable_parameters"],sum(p.numel() for p in self.source.parameters()))
        self.assertEqual(report["grpo_test"]["greedy"]["examples"],27)
        mem=report["tensor_payload"]
        self.assertEqual(mem["counted_bytes"],sum(v for k,v in mem.items() if k!="counted_bytes"))

    def test_learned_reward(self):
        reward=RewardModel(self.source)
        report=run(self.source,iterations=1,groups=1,group_size=2,epochs=1,
                   max_new=4,eval_every=1,reward_model=reward)
        self.assertEqual(report["reward_mode"],"learned")
        self.assertTrue(report["checks"]["reward_unchanged"])
        self.assertGreater(report["tensor_payload"]["reward_parameter_bytes"],0)

    def test_matched_comparison(self):
        kwargs=dict(iterations=1,epochs=1,max_new=4,eval_every=1)
        ppo=run_ppo(self.source,batch=4,**kwargs)
        grpo=run(self.source,groups=2,group_size=2,**kwargs)
        matched=compare(ppo,grpo)
        self.assertEqual(matched["matched_workload"]["batch"],4)
        self.assertGreater(matched["ppo"]["trainable_parameters"],matched["grpo"]["trainable_parameters"])
        grpo["workload"]["batch"]=8
        with self.assertRaises(ValueError):
            compare(ppo,grpo)


if __name__=="__main__":
    unittest.main()

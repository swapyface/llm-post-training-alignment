import tempfile
from pathlib import Path
import unittest

import torch

from llm_alignment.data import BOS, EOS, PAD, instruction_splits
from llm_alignment.model import Decoder, ModelConfig
from llm_alignment.lora import fingerprint
from llm_alignment.ppo import ActorCritic, clipped_policy_loss, collect, gae, run, update
from llm_alignment.reward import RewardModel
from llm_alignment.rollout import Trajectory, action_logps, correctness, generate_batch, pack, terminal_rewards


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.source=Decoder(ModelConfig(width=16,layers=1))

    def test_gae_mask_and_terminal(self):
        rewards=torch.tensor([[0.,0.,1.,0.],[0.,2.,0.,0.]])
        values=torch.tensor([[9.,.2,.4,8.],[.5,.6,9.,9.]])
        mask=torch.tensor([[False,True,True,False],[True,True,False,False]])
        adv,returns=gae(rewards,values,mask,gamma=1.,lam=1.)
        torch.testing.assert_close(adv,torch.tensor([[0.,.8,.6,0.],[1.5,1.4,0.,0.]]))
        torch.testing.assert_close(returns,torch.tensor([[0.,1.,1.,0.],[2.,2.,0.,0.]]))

    def test_clipping_both_directions(self):
        old=torch.zeros(2)
        new=torch.tensor([1.5,.5]).log().requires_grad_()
        loss=clipped_policy_loss(new,old,torch.tensor([1.,-1.]),.2)
        self.assertAlmostEqual(loss.item(),-.2,places=6)
        loss.backward()
        torch.testing.assert_close(new.grad,torch.zeros_like(new))
        self.assertAlmostEqual(clipped_policy_loss(old,old,torch.ones(2),.2).item(),-1.)

    def test_pack_and_eos_reward(self):
        ts=[Trajectory([BOS,1,2],[97,EOS]),Trajectory([BOS,4],[98])]
        x,y,mask=pack(ts)
        self.assertEqual(y[mask].tolist(),[97,EOS,98])
        self.assertEqual(mask.sum(1).tolist(),[2,1])
        self.assertEqual(correctness(ts[0],"a"),(1.,True))
        self.assertEqual(correctness(ts[1],"b"),(.5,False))
        self.assertEqual(correctness(ts[0],"b"),(0.,False))
        self.assertEqual(x.shape,y.shape)

    def test_samples_reproducible_and_legal(self):
        ex=instruction_splits()["train"][:4]
        a=generate_batch(self.source,ex,4,torch.Generator().manual_seed(42))
        b=generate_batch(self.source,ex,4,torch.Generator().manual_seed(42))
        self.assertEqual(a,b)
        for t in a:
            self.assertTrue(t.actions)
            self.assertNotIn(BOS,t.actions)
            self.assertNotIn(PAD,t.actions)
            self.assertNotIn(EOS,t.actions[:-1])
        lp=action_logps(torch.zeros(259))
        self.assertEqual(lp.exp()[PAD].item(),0.)
        self.assertAlmostEqual(lp.exp().sum().item(),1.,places=6)

    def test_collected_old_policy_ratio_and_reference(self):
        actor=ActorCritic(self.source)
        ref=self.source.requires_grad_(False)
        ex=instruction_splits()["train"][:4]
        rollout,metrics=collect(actor,ref,ex,torch.Generator().manual_seed(5),4,.05,1.,.95)
        x,y,mask,old,adv,returns=rollout
        with torch.no_grad():
            new=action_logps(actor(x)[0]).gather(-1,y.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(new[mask],old[mask],rtol=0,atol=0)
        self.assertAlmostEqual(metrics["sampled_kl_per_token"],0.,places=6)
        self.assertFalse(returns.requires_grad)
        self.assertAlmostEqual(adv[mask].mean().item(),0.,places=5)
        before=fingerprint(ref)
        update(actor,torch.optim.AdamW(actor.parameters(),lr=.001),rollout,.2,.5,.01,2)
        self.assertEqual(fingerprint(ref),before)

    def test_learned_reward_path(self):
        reward=RewardModel(self.source)
        examples=instruction_splits()["train"][:2]
        ts=generate_batch(self.source,examples,4,torch.Generator().manual_seed(1))
        scores,oracle=terminal_rewards(ts,examples,reward)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertEqual(scores.shape,(2,))
        self.assertEqual(len(oracle),2)
        report=run(self.source,iterations=1,batch=2,epochs=1,max_new=4,eval_every=1,reward_model=reward)
        self.assertEqual(report["reward_mode"],"learned")
        self.assertTrue(report["checks"]["reward_unchanged"])

    def test_checkpoint_smoke(self):
        before=fingerprint(self.source)
        with tempfile.TemporaryDirectory() as d:
            report=run(self.source,iterations=2,batch=4,epochs=2,max_new=4,eval_every=1,
                       checkpoint=Path(d)/"ppo.pt")
        self.assertEqual(fingerprint(self.source),before)
        self.assertTrue(report["checks"]["checkpoint_reload_exact"])
        self.assertTrue(report["checks"]["final_policy_changed"])
        self.assertEqual(report["ppo_test"]["greedy"]["examples"],27)
        self.assertEqual(len(report["training_history"]),2)
        self.assertGreater(report["rollouts_per_second"],0.)


if __name__=="__main__":
    unittest.main()

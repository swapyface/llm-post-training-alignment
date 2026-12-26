import copy
import unittest

import torch

from llm_alignment.data import BOS, EOS, instruction_splits, encode
from llm_alignment.evaluation import (POLICY_PATHS,best_of_n,choose_indices,metrics,
                                      paired_bootstrap,perturbations,run)
from llm_alignment.lora import fingerprint
from llm_alignment.model import Decoder,ModelConfig
from llm_alignment.reward import RewardModel
from llm_alignment.rollout import Trajectory


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.source=Decoder(ModelConfig(width=16,layers=1))
        self.reward=RewardModel(self.source)
        self.examples=instruction_splits()["test"][:4]

    def test_strict_failure_partition(self):
        trajectories=[Trajectory([BOS],encode(self.examples[0].response)+[EOS]),
                      Trajectory([BOS],encode(self.examples[1].response)),
                      Trajectory([BOS],[EOS]),Trajectory([BOS],[ord("?"),EOS])]
        report=metrics(trajectories,self.examples)
        self.assertEqual(report["strict_exact_match"],.25)
        self.assertEqual(report["failure_counts"],{"correct":1,"missing_eos":1,
                                                  "empty_response":1,"incorrect_response":1})
        self.assertEqual(report["eos_rate"],.75)

    def test_bootstrap_identity_and_pairing(self):
        a=[.2,.4,.8]
        self.assertEqual(paired_bootstrap(a,a,repeats=30)["percentile_95"],[0.,0.])
        r=paired_bootstrap([1.,1.,1.],[0.,0.,0.],repeats=30)
        self.assertEqual(r["mean_delta"],1.)
        self.assertEqual(r["percentile_95"],[1.,1.])
        self.assertEqual(r,paired_bootstrap([1.,1.,1.],[0.,0.,0.],repeats=30))

    def test_stable_prefix_ranking(self):
        scores=torch.tensor([[1.,3.,3.],[4.,0.,5.]])
        self.assertEqual(choose_indices(scores,1).tolist(),[0,0])
        self.assertEqual(choose_indices(scores,2).tolist(),[1,0])
        self.assertEqual(choose_indices(scores,3).tolist(),[1,2])
        with self.assertRaises(ValueError):
            choose_indices(scores,4)

    def test_constant_reward_ties(self):
        with torch.no_grad():
            self.reward.head.weight.zero_()
        report=perturbations(self.reward,self.examples)
        self.assertEqual(len(report),4)
        for row in report.values():
            self.assertEqual(row["ties"],4)
            self.assertEqual(row["wrong_preferred"],0)
        sweep=best_of_n(self.source,self.reward,self.examples,4,4,7)
        self.assertEqual(sweep["candidate_count"],16)
        first,last=sweep["curve"]
        self.assertEqual(first["learned"],last["learned"])
        self.assertGreaterEqual(last["oracle"]["mean_oracle_reward"],first["oracle"]["mean_oracle_reward"])

    def test_full_readonly_evaluation(self):
        models={k:copy.deepcopy(self.source) for k in POLICY_PATHS}
        before=fingerprint(self.source)
        reward_before=fingerprint(self.reward)
        report=run(models,self.reward,samples=1,max_new=4,candidates=2,bootstrap=10)
        self.assertEqual(set(report["policies"]),set(POLICY_PATHS))
        self.assertTrue(report["checks"]["weights_unchanged"])
        self.assertEqual(fingerprint(self.reward),reward_before)
        for k,m in models.items():
            self.assertEqual(fingerprint(m),before)
            self.assertEqual(report["policies"][k]["preferences"]["teacher_forced_kl_per_token"],0.)
            self.assertEqual(report["policies"][k]["paired_sampled_reward_delta_vs_sft"]["mean_delta"],0.)
            self.assertEqual(sum(report["policies"][k]["greedy"]["failure_counts"].values()),27)


if __name__=="__main__":
    unittest.main()

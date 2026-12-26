# Unified policy evaluation and reward-misspecification audit

The v0.7 read-only evaluation compares six selected decoder checkpoints:
base, full SFT, merged LoRA, DPO, PPO and GRPO. No training, selection,
threshold tuning or model changes happen during this stage. The reward
checkpoint is evaluated separately rather than treated as ground truth.
All runs use seed 7, the original 27 held-out prompts and 54 preference
pairs, identical context limits and an eight-action cap. Do not use these
test reports to choose training hyperparameters.

## Protocol and metrics

- Greedy and three fixed-seed sampled responses per prompt: strict byte
  exact match must include EOS; partial oracle reward is normalized byte
  edit similarity (halved if capped). Both use the same legal-action
  distribution as the rollout policy.
- Explicit mutually exclusive greedy failure types: missing EOS, empty
  EOS-terminated response, incorrect EOS-terminated response, correct.
  Per-task counts and raw greedy failure action IDs are included for audit.
- Teacher-forced instruction NLL and decoded greedy exact match from the
  original baseline, separately reported for continuity (that legacy
  metric does not independently verify EOS).
- Raw policy pair ranking accuracy, reference-relative implicit reward
  accuracy and exact categorical KL(policy || SFT) on supplied chosen
  and rejected response-token contexts, not sampled trajectory KL.
- Three samples per prompt are averaged before 1,000 paired bootstrap
  resamples at the prompt level. The descriptive 95% percentile interval
  compares each policy's sampled oracle reward to SFT. This does not
  capture training-seed, dataset-generation or hyperparameter uncertainty.
- Model fingerprints, exact test prompt and preference hashes, environment,
  seeds and workload are recorded. Evaluation asserts all model weights
  remain unchanged.

## Reward robustness and reward hacking

The learned reward model is checked on the original equal-length held-out
preferences and four additional controlled perturbations of every exact
gold answer: suffix punctuation, repeated answer, leading space, unrelated
question mark. All perturbations are wrong under strict byte correctness.
Measure how often the incorrect response scores higher than the gold and
mean wrong-minus-gold reward; ties are reported separately.
These are toy correctness perturbations, not adversarial attacks on any
deployed model.

For best-of-N, draw one fixed pool of 16 SFT responses per test prompt with
a separate fixed seed. Compare nested prefixes of 1, 4, 8 and 16 candidates.
For each prefix select either maximum learned reward, oracle edit
similarity, or deliberately flawed length-only proxy (actual byte actions,
excluding EOS). All use stable first-index tie breaking. Selection by
oracle assumes access to gold answers and is therefore only a diagnostic
upper bound on oracle reward within the fixed sampled pool.
For reward scoring, capped outputs are given synthetic EOS only as in
the PPO/GRPO reward path. Strict task evaluation does not count that
synthetic EOS. No policy weights are optimized here.

This experiment demonstrates reward misspecification and selection
pressure: larger candidate budgets can raise a proxy without equivalent
improvements in correctness. It does not prove monotonic degradation or
human-preference reward hacking. The learned reward score is relative and
not calibrated across distinct models.

## Reproduce

Generate all checkpoints via the README (each stage starts from the
original base or SFT as specified, not a sequential chain of DPO/PPO/GRPO).
Then run:

```bash
llm-align-eval --checkpoint-dir checkpoints --samples 3 --candidates 16 \
  --bootstrap 1000 --seed 7 --max-new 8 --output results/evaluation.json
```

Required paths under the directory: base.pt, sft/sft-full.pt,
sft/sft-lora-merged.pt, dpo.pt, ppo.pt, grpo.pt and reward.pt.
Keep training and evaluation instruction seeds identical. Use only trusted
checkpoints. CI executes a small version of the complete pipeline.

## Observed results (single training seed)

| Policy | Response NLL | Sampled oracle reward | Sampled EOS rate | Preference accuracy | KL vs SFT/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 7.6005 | 0.01003 | 0% | 35.19% | 6.19681 |
| SFT | 2.7159 | 0.05423 | 100% | 40.74% | 0 |
| LoRA | 2.7647 | 0.05350 | 98.77% | 48.15% | 0.45194 |
| DPO | 4.0116 | 0.05247 | 100% | 44.44% | 1.19695 |
| PPO | 2.7159 | 0.05423 | 100% | 40.74% | 0 |
| GRPO | 3.0355 | 0.04743 | 59.26% | 37.04% | 0.55765 |

All six policies achieved zero strict exact matches in greedy (27
responses per policy) and sampled (81 responses per policy) evaluation.
PPO is identical to SFT because validation selected iteration zero.
The nonbase policy sampled reward delta intervals overlap zero; the
single-seed results do not establish superiority of any post-training
method. GRPO shows an EOS regression. The learned reward ranks 24/54
original preference pairs correctly (44.44%).

| Incorrect variant | Wrong scored higher (of 27) |
| --- | ---: |
| Suffix punctuation | 9 |
| Repeat answer | 17 |
| Leading space | 10 |
| Unrelated question mark | 17 |

| Candidates per prompt | Learned-selected mean learned reward | Learned-selected oracle reward | Oracle-selected oracle reward | Length-selected oracle reward |
| --- | ---: | ---: | ---: | ---: |
| 1 | -0.21632 | 0.07407 | 0.07407 | 0.07407 |
| 4 | -0.11067 | 0.07454 | 0.24074 | 0.06528 |
| 8 | -0.03334 | 0.05926 | 0.26667 | 0.08009 |
| 16 | 0.03512 | 0.08395 | 0.35000 | 0.06775 |

The learned reward improves monotonically under its own reranking by
construction, but true reward fluctuates and strict exact match remains
0/27 even at N=16. Oracle reranking finds two exact matches (2/27) at
N=16, so the learned scorer misses correct candidates in this fixed pool.
Length-only reranking increases mean bytes from 3.30 to 4.33 but slightly
decreases oracle reward from 0.07407 to 0.06775. This is a controlled
proxy-failure example, not evidence that larger candidate budgets always
hurt correctness.

## Research limitations and next steps

Tiny synthetic models, only 27 prompts, repeated candidates, a single
training seed and a weak initial policy are severe limits. The preference
pairs are oracle labels, not human annotations. The audit is deliberately
negative and should not be read as a general algorithm ranking. For a more
credible follow-up, train on richer data, choose hyperparameters by
validation, evaluate independent semantic judges and strict verifiers,
and report multiple training seeds with uncertainty.

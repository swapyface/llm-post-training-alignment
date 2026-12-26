# LLM Post-Training & Alignment Framework

A CPU-first experimental PyTorch framework for studying instruction tuning, preference learning and alignment. v0.7 includes a deterministic causal-decoder baseline, supervised fine-tuning (SFT), low-rank adaptation (LoRA), pairwise preference reward modeling, Direct Preference Optimization (DPO), online Proximal Policy Optimization (PPO), and Group Relative Policy Optimization (GRPO) implemented directly in PyTorch. It is not a pretrained general-purpose LLM. Unified evaluation and synthetic reward-misspecification audits are implemented.

## Run

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
llm-align-baseline --steps 60 --checkpoint checkpoints/base.pt --output results/baseline.json
llm-align-sft --base checkpoints/base.pt --steps 200 --batch 8 --eval-every 20 --output-dir checkpoints/sft --output results/sft.json
llm-align-reward --sft checkpoints/sft/sft-full.pt --steps 200 --batch 16 --checkpoint checkpoints/reward.pt --output results/reward.json
llm-align-dpo --sft checkpoints/sft/sft-full.pt --steps 200 --batch 16 --checkpoint checkpoints/dpo.pt --output results/dpo.json
llm-align-ppo --sft checkpoints/sft/sft-full.pt --iterations 60 --batch 16 --checkpoint checkpoints/ppo.pt --output results/ppo.json
llm-align-grpo --sft checkpoints/sft/sft-full.pt --iterations 60 --groups 4 --group-size 4 --checkpoint checkpoints/grpo.pt --output results/grpo.json --ppo-report results/ppo.json --comparison-output results/rl-comparison.json
llm-align-eval --checkpoint-dir checkpoints --samples 3 --candidates 16 --output results/evaluation.json
```

## Technical design

- Byte tokenizer with separate BOS, EOS and padding tokens.
- Causal decoder-only Transformer using PyTorch scaled dot-product attention.
- Deterministic neutral-text training corpus and separate validation records.
- Synthetic instruction tasks: addition, string reversal and uppercase conversion; split input values before building examples.
- Next-token response masking, including EOS, excludes prompt and padding from instruction objective.
- Base-model held-out NLL, instruction-test response-token NLL, greedy exact match, and per-task counts.
- Versioned model-only checkpoint; no optimizer-resume claim. Use only trusted checkpoints.

The base model trains on neutral synthetic text, not the instruction split. The test metrics are a deliberately low-capability reference, not evidence of general reasoning or instruction following. SFT trains only on the instruction training split and uses validation for model selection. Synthetic tasks and CPU timing are not comparable to pretrained foundation-model benchmarks.

## Measured CPU reference

[Raw benchmark](benchmarks/cpu-baseline.json): 84,576 parameters, 60 optimization steps, batch 8, context 64, one CPU thread.

| Metric | Observed |
| --- | ---: |
| Initial held-out neutral-text NLL | 5.57159 |
| Final held-out neutral-text NLL | 0.77310 |
| Training throughput | 37,223 tokens/s |
| Pre-alignment instruction response NLL | 7.60052 |
| Instruction test exact match | 0 / 27 |

This deliberately weak pre-alignment baseline learns the neutral corpus but does not solve held-out instructions. The SFT comparison uses this reference on the same test data; do not tune on the test set. Timing is a single CPU observation.

## Matched SFT / LoRA experiment (v0.2)

[Implementation and experimental protocol](docs/sft.md) · [Raw CPU report](benchmarks/sft-cpu-reference.json)

From the same base checkpoint, both variants receive 200 AdamW updates with identical sampled examples, batch size 8, learning rate 0.003 and seed 7. Validation NLL selects checkpoints; the 27-example test split is used only for reporting.

| Metric | Base | Full SFT | LoRA (rank 8) |
| --- | ---: | ---: | ---: |
| Trainable parameters during SFT | — | 84,576 | 14,744 |
| Held-out response NLL | 7.6005 | 2.7159 | 2.7647 |
| Exact match (decoded greedy output) | 0/27 | 0/27 | 0/27 |
| Best validation NLL | — | 2.5472 | 2.6765 |
| AdamW tensor payload (bytes) | — | 676,724 | 118,024 |
| Saved model/adapter file (bytes) | — | 348,000 | 65,166 |
| Training examples/s (single run) | — | 661 | 559 |

LoRA uses 82.6% fewer trainable parameters and optimizer tensor bytes than full SFT, with a held-out NLL difference of 0.0488. The adapter alone needs the exact base checkpoint to load. These are tensor-payload measurements, not peak process or GPU memory. Lower NLL does not establish instruction-following success: neither variant gets a test example exactly correct. CPU throughput is illustrative and LoRA was slower in this run.

## Preference reward modeling (v0.3)

[Architecture and protocol](docs/reward.md) · [Raw CPU report](benchmarks/reward-cpu-reference.json)

A 72,192-parameter reward model copies the SFT backbone and learns a scalar EOS
score with Bradley–Terry ranking loss. There are 252 training, 54 validation and
54 test pairs (two incorrect, equal-length candidates per prompt). All pairs
from a prompt remain within its original SFT split. Train for 200 steps with
batch size 16, selecting on validation pairwise NLL (step 20 in this run).

| Held-out metric | Constant scores | Initial random head | Selected reward model |
| --- | ---: | ---: | ---: |
| Pair ranking accuracy | 50.00% | 55.56% | 44.44% |
| Pairwise NLL | 0.69315 | 0.69293 | 0.69449 |
| Brier score | 0.25000 | 0.24989 | 0.25067 |

The selected model ranks only 24 of 54 held-out pairs correctly, below chance
and below its initial random head. Training throughput was 503 pairs/s on one
CPU thread. Adapter-independent reward checkpoint reload is exact and source
weights remain unchanged. This negative result is intentionally preserved:
the tiny model cannot reliably discriminate these hard correctness negatives.
Do not interpret it as evidence of human-alignment capability or use this
reward model as a trusted policy-quality metric. Later RL experiments need
independent ground-truth evaluation. No hyperparameter tuning on test data.

## Direct Preference Optimization (v0.4)

[Objective and protocol](docs/dpo.md) · [Raw CPU report](benchmarks/dpo-cpu-reference.json)

The DPO policy starts from SFT and optimizes a reference-relative margin
without a separate reward model. The reference is frozen and its 252 training
pair scores are cached (2,016 bytes). Validation selects step 60 of 200
(beta 0.1, learning rate 0.0003, batch 16).

| Held-out metric | SFT reference | DPO policy |
| --- | ---: | ---: |
| Raw policy pair ranking accuracy | 40.74% | 44.44% |
| Implicit-reward ranking accuracy | 50.00% | 48.15% |
| DPO loss | 0.69315 | 0.73884 |
| Instruction response NLL | 2.71588 | 4.01163 |
| Greedy instruction exact match | 0/27 | 0/27 |
| Teacher-forced KL per response token (nats) | 0 | 1.19695 |

Raw preference accuracy improved slightly (22 to 24 correct out of 54), but
the selected policy degraded instruction likelihood and did not generalize
in the relative preference objective. KL uses supplied candidate contexts,
not sampled policy trajectories. This is a single synthetic run, not a
claim that DPO improves model quality. The checkpoint reload and frozen
reference checks passed; throughput was 486 training pairs/s.

## Online PPO (v0.5)

[Algorithm and protocol](docs/ppo.md) · [Raw CPU report](benchmarks/ppo-cpu-reference.json)

The actor-critic samples actual byte/EOS responses, computes GAE, applies
a sampled reference KL penalty and optimizes a clipped PPO surrogate.
The default terminal reward is edit similarity with an EOS requirement
for strict success; a frozen learned reward is optional. The reference run
uses 60 iterations, 16 rollouts each, two update epochs per batch.

| Held-out metric | SFT | Selected PPO |
| --- | ---: | ---: |
| Greedy oracle reward | 0.05556 | 0.05556 |
| Fixed-seed sampled oracle reward | 0.06085 | 0.06085 |
| Strict greedy exact match | 0/27 | 0/27 |
| Strict sampled exact match | 0/27 | 0/27 |
| Instruction response NLL | 2.71588 | 2.71588 |

The PPO training updates change the actor, but no checkpoint exceeds the
initial validation oracle reward of 0.08333. Iteration zero is selected,
so the selected PPO checkpoint is identical to SFT. This is a negative
experimental result, included without test-set tuning. The run exercises
online RL with an oracle proxy, not RL from human feedback. A learned
reward path is implemented but not used in this reference result.

## Critic-free GRPO (v0.6)

[Algorithm and protocol](docs/grpo.md) · [GRPO raw report](benchmarks/grpo-cpu-reference.json) · [Matched PPO raw report](benchmarks/ppo-matched-v06.json) · [Comparison](benchmarks/rl-comparison.json)

GRPO draws four completions for each of four prompts per iteration and
normalizes terminal rewards within each group. It trains using a clipped
surrogate with a sampled reference KL term and no learned critic. PPO and
GRPO use the same 960-completion budget and common optimizer settings.

| Metric | PPO | GRPO |
| --- | ---: | ---: |
| Selected iteration | 0 | 40 |
| Validation oracle reward | 0.08333 | 0.12037 |
| Held-out greedy exact match | 0/27 | 0/27 |
| Held-out greedy oracle reward | 0.05556 | 0.05556 |
| Held-out sampled oracle reward | 0.06085 | 0.04028 |
| Held-out instruction NLL | 2.71588 | 3.03549 |
| Trainable parameters | 84,625 | 84,576 |
| Counted tensor payload (bytes) | 1,712,844 | 1,710,500 |
| Training completions/s | 217.48 | 217.31 |

GRPO improves validation but not held-out greedy reward; sampled quality
worsens. 35.42% of groups have no reward variance, providing no relative
policy signal. The tiny critic removal yields just 0.14% lower measured
tensor payload. This is not peak RAM/GPU memory or a general speed
comparison. Prompt draws, KL formulations and objective weighting differ;
both runs use synthetic correctness rewards, not human feedback. See the
protocol for measurement exclusions and interpretation.

## Unified evaluation and reward-misspecification audit (v0.7)

[Research protocol and results](docs/evaluation.md) · [Raw audit report](benchmarks/evaluation-cpu-reference.json)

Evaluate all six selected policies on the same 27 held-out prompts, 54
preference pairs and three fixed sampled completions per prompt. Report
strict exact match, response NLL, EOS failures, policy drift against SFT,
per-task metrics and prompt-cluster bootstrap intervals.

| Policy | Response NLL | Sampled oracle reward | Sampled EOS rate |
| --- | ---: | ---: | ---: |
| Base | 7.6005 | 0.01003 | 0% |
| SFT | 2.7159 | 0.05423 | 100% |
| LoRA | 2.7647 | 0.05350 | 98.77% |
| DPO | 4.0116 | 0.05247 | 100% |
| PPO | 2.7159 | 0.05423 | 100% |
| GRPO | 3.0355 | 0.04743 | 59.26% |

All strict exact-match scores were zero under greedy and fixed sampled
evaluation. The PPO checkpoint is identical to SFT. The learned reward
prefers repeated wrong answers over gold for 17/27 prompts.
In a fixed 16-candidate SFT pool, reward-only selection raises mean learned
score from -0.21632 to 0.03512 but finds no exact matches. Oracle selection
finds 2/27 and achieves mean oracle reward 0.35. The length-only proxy
increases response length but slightly reduces oracle reward. These
are controlled proxy-misspecification findings, not human-feedback or
general-purpose alignment evidence. See the research report for
uncertainty, failure counts, and limits.

## Roadmap

| Milestone | Scope |
| --- | --- |
| v0.1 | Foundation and pre-alignment baseline (implemented) |
| v0.2 | Supervised fine-tuning and LoRA (implemented) |
| v0.3 | Preferences and reward modeling (implemented) |
| v0.4 | DPO (implemented) |
| v0.5 | PPO (implemented) |
| v0.6 | GRPO (implemented) |
| v0.7 | Comparative evaluation and reward hacking experiments (implemented) |
| v1.0 | Profiling, Docker, CI and documentation |

No external model, paid API or GPU required for v0.1–v0.7.

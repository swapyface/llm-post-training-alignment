# Group Relative Policy Optimization (GRPO)

GRPO reuses the SFT decoder, frozen reference, action mask, batched rollout
generator and terminal correctness rewards from PPO. Unlike PPO, it has no
learned critic or GAE. For each of G prompts drawn from the training split,
sample K completions from the current policy and place the completions in
a contiguous same-prompt group. The terminal reward defaults to the oracle
edit-similarity proxy (strict success still requires correct bytes and EOS).
The optional frozen learned reward is supported, but the benchmark does not
claim RL from human feedback.

## Objective

For a group of K completion rewards, the completion advantage is

    A[i] = (r[i] - mean(r)) / (population_std(r) + 1e-8)

A constant-reward group receives all-zero advantages. Each response token
inherits its completion advantage. The old policy and reference log
probabilities are cached once per rollout batch and detached. With
q = exp(new_logp - old_logp), use the clipped surrogate

    surrogate = min(q * A, clip(q, 1-epsilon, 1+epsilon) * A)

For each sampled action, define d = reference_logp - new_logp and the
nonnegative sampled reference KL estimator

    k = exp(d) - d - 1

Its expectation equals categorical KL(policy || reference) under current-policy
sampling. Reusing old-policy actions across update epochs makes this a
sampled surrogate, not exact KL at the updated policy. Unlike PPO's
reward shaping, put the reference KL term directly in the GRPO objective.
Use expm1 for numerical stability and mask before exponentiation.

Each completion averages its objective over actual response actions, then
the batch averages across completions (so longer responses do not
automatically get larger weight). Prompt/pad tokens are excluded. Optimize
negative clipped surrogate + beta * k - entropy coefficient * entropy,
with AdamW and gradient clipping. The entropy term is an explicit optional
regularizer used in the reference comparison; setting it to zero removes it.
Groups with zero reward variance have zero policy-surrogate gradient but
still receive regularization gradients. Record zero-variance fraction,
group reward standard deviation, clip fraction, sampled old/reference
log ratio and approximate old-to-updated-policy KL.

## Reproduce and compare

Run the baseline and SFT commands in the README. Keep seed 7 to preserve
the original train/validation/test partitions. The following commands
reproduce the matched-budget experiment:

```bash
llm-align-ppo --sft checkpoints/sft/sft-full.pt --iterations 60 --batch 16 \
  --epochs 2 --output results/ppo-matched.json
llm-align-grpo --sft checkpoints/sft/sft-full.pt --iterations 60 --groups 4 \
  --group-size 4 --epochs 2 --checkpoint checkpoints/grpo.pt \
  --output results/grpo.json --ppo-report results/ppo-matched.json \
  --comparison-output results/rl-comparison.json
```

Both run 960 sampled completions and 120 full-batch update epochs with the
same initial SFT, reward mode, seed, cap, learning rate, clip epsilon,
KL coefficient, entropy coefficient and CPU thread count. The prompt draws
are not identical (PPO samples 16 prompts, GRPO samples 4 with 4 completions
each); the loss weighting and KL formulations also differ. This is budget
matching, not a controlled estimate of the effect of critic removal.
The comparison CLI rejects mismatched shared settings and source hashes.
It selects each checkpoint by greedy validation oracle reward, including
iteration zero, before reporting held-out results. The selected decoder
checkpoint is model-only and reload-checked, not a resumable optimizer
checkpoint. Source and reference fingerprints must remain unchanged.

## Memory accounting

Measure actual tensor payload at the final training iteration: trainable
parameters, gradients, AdamW tensor state, frozen reference/reward parameters
and the retained rollout tensors. Excludes the caller's source model,
validation selection copies, activation tensors, temporary buffers,
allocator overhead and Python/runtime RSS. Variable completion lengths
affect the final rollout tensor size. It is not peak process or GPU memory.

## Observed single-seed result

| Metric | PPO | GRPO |
| --- | ---: | ---: |
| Selected iteration | 0 | 40 |
| Validation oracle reward | 0.08333 | 0.12037 |
| Test greedy oracle reward | 0.05556 | 0.05556 |
| Test sampled oracle reward | 0.06085 | 0.04028 |
| Test strict exact match (greedy) | 0/27 | 0/27 |
| Test sampled EOS rate | 100% | 48.15% |
| Test instruction response NLL | 2.71588 | 3.03549 |
| Trainable parameters | 84,625 | 84,576 |
| Counted tensor payload (bytes) | 1,712,844 | 1,710,500 |
| Training completions/s | 217.48 | 217.31 |

GRPO selected a different checkpoint but did not improve held-out greedy
task quality; sampled performance and instruction NLL worsened. The mean
zero-variance group fraction was 35.42%, illustrating sparse learning
signal even with partial credit. Both methods took approximately the same
time; the tiny shared-backbone PPO value head has only 49 parameters.
The counted GRPO payload was 0.14% smaller, not a large memory saving.
These single CPU observations do not establish an efficiency or quality
advantage at foundation-model scale. The negative held-out result is preserved
without test-set tuning.

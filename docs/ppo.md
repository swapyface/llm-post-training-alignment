# Proximal Policy Optimization (PPO)

This milestone implements online, token-level PPO on the existing tiny decoder.
The actor starts from the full-SFT checkpoint. A zero-initialized linear value
head shares the actor's Transformer hidden states; the frozen SFT reference
is a separate copy and receives no gradients. The default reward is an
algorithmic correctness proxy rather than the unreliable v0.3 learned reward.
The optional learned reward path is supported for later reward-hacking
experiments; this reference benchmark is **not** a human-feedback RLHF result.

## Rollouts and rewards

Sample response bytes and EOS autoregressively from the current policy; BOS
and PAD actions are excluded in both policy and reference distributions.
Each prompt is taken from the original instruction training split. Rollouts
end on EOS or at the configured generation cap (treated as a terminal
finite-horizon episode, not a continuing episode needing bootstrap).
The state is the prompt and all previously sampled actions; only actual
response actions enter the policy/value objective, including EOS.

The oracle terminal reward is 1 minus byte-level edit distance divided by
the greater of answer length and target length (at least one). Without EOS,
multiply this similarity by 0.5. Strict exact match requires the exact
target bytes followed by EOS. Training uses partial credit; the separate
binary exact-match metric prevents partial credit from being mistaken for
task success. Optionally load the frozen reward checkpoint with
`--reward-checkpoint checkpoints/reward.pt`; its scalar score replaces
the oracle terminal reward. The learned scorer gets an appended EOS on capped
rollouts solely for reward scoring (not as an actor action). Its scores are
not calibrated and its prior held-out accuracy was below chance.

The KL penalty is applied to each sampled action as
`-kl_beta * (old_logp - reference_logp)`. This is a sampled log-ratio
estimate of KL, not exact categorical KL; individual values and finite-batch
averages may be negative. The terminal task reward is added to the last
actual action. The old log probabilities, values and advantages are computed
before updates and detached for all PPO epochs.

## Optimization

For each trajectory, GAE estimates advantages by traversing the valid action
positions backward:

    delta[t] = reward[t] + gamma * value[t+1] - value[t]
    advantage[t] = delta[t] + gamma * lambda * advantage[t+1]

Terminal next value and padding are zero. Returns are the unnormalized
advantages plus old values. Standardize valid-token advantages over the rollout
batch. For multiple full-batch epochs, optimize the clipped surrogate:

    ratio = exp(new_logp - old_logp)
    policy_loss = -mean(min(ratio * A, clip(ratio, 1-eps, 1+eps) * A))
    total_loss = policy_loss + value_coef * MSE(value, returns)
                 - entropy_coef * entropy

The value head is trained with ordinary MSE (no value clipping). Gradients are
clipped, and the rollout is refreshed between iterations. Record the
old-policy approximate update KL (mean(ratio - 1 - log(ratio))), clipped
fraction, entropy and value loss after each update. This diagnostic is distinct
from the sampled reference KL penalty. No adaptive KL controller, minibatch
scheduler or distributed training is implemented.

## Reproduce

Follow README baseline and SFT commands, then:

```bash
llm-align-ppo --sft checkpoints/sft/sft-full.pt --iterations 60 --batch 16 \
  --epochs 2 --max-new 8 --lr 0.0003 --kl-beta 0.05 --epsilon 0.2 \
  --gamma 1 --lam 0.95 --seed 7 --eval-every 10 \
  --checkpoint checkpoints/ppo.pt --output results/ppo.json
```

Keep the instruction seed identical to SFT. Select by mean greedy oracle
reward on validation, including iteration zero and retaining the earliest
checkpoint on ties. Only after selection compare SFT and PPO on the held-out
27 instructions, with greedy and one fixed-seed sample per prompt; also
report the earlier baseline's teacher-forced response NLL and decoded
exact match for continuity. The strict PPO exact match separately requires
EOS and disallows special actions. No optimization uses test examples.

The selected actor checkpoint is a standalone decoder compatible with the
baseline loader; it intentionally excludes critic and optimizer state, so is
not a resume checkpoint. Reload is verified exactly on validation inputs.
Source and frozen reference weights are fingerprint-checked. The report
distinguishes whether the last trained policy changed from whether a changed
policy was selected. CPU timing includes rollout and optimization, excluding
validation and test.

## Observed reference outcome

The run collects 960 sampled training rollouts over 60 iterations (120
full-batch PPO update epochs). Validation oracle reward at iteration zero
is 0.08333; subsequent values are 0.07407, 0.08333, 0.07407, 0.03704,
0.05556 and 0.07407. The actor weights change during PPO, but no checkpoint
beats the initial validation reward. Iteration zero is therefore correctly
selected. The reported SFT and selected-PPO test metrics are identical:
greedy oracle reward 0.05556, fixed-sample reward 0.06085, strict exact match
0/27 in both modes and instruction NLL 2.71588. This is a failed policy
improvement experiment, not an assertion that PPO is ineffective generally.
The tiny SFT policy is weak; a stronger base, more diverse data and
validation-only hyperparameter sweeps are needed. We preserve the negative
result rather than choose a checkpoint using test performance.

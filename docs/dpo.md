# Direct Preference Optimization

DPO optimizes a policy directly on preferred/rejected responses, without
training or querying a separate reward model. This implementation starts from
the same full-SFT checkpoint as the reward experiment and uses the same 360
synthetic preference pairs. No external service, GPU, or RL rollout is needed.

## Objective

For a prompt x, let c be the chosen response and r the rejected response.
Let logp(y|x) be the sum of response-token log probabilities (including EOS)
from the trainable policy and logref(y|x) the corresponding frozen SFT score.

    delta = (logp(c|x) - logp(r|x)) - (logref(c|x) - logref(r|x))
    loss = mean(softplus(-beta * delta))

This is the stable negative log-sigmoid form. At initialization the policy and
reference are identical, giving delta = 0 and loss ln(2). The policy gradient
increases its relative chosen/rejected margin; the reference receives no
gradient. It does not guarantee increasing absolute likelihood of the chosen
response.

The implementation masks prompt and padding labels, includes EOS, and sums
rather than averages token log probabilities. It uses AdamW with gradient
clipping and caches both frozen reference scores for every training pair once
(252 x 2 float32 values = 2,016 bytes in this reference run).
Reference and source fingerprints are checked after training. The selected
policy checkpoint uses the baseline model format and exact reload is verified
on validation inputs. Keep the data seed identical to the SFT checkpoint's
training split.

## Evaluation and selection

Use only the validation DPO loss to select a checkpoint (including step zero).
Then compare the selected policy and the frozen SFT reference on the same test
set. Raw policy ranking accuracy compares chosen and rejected sequence log
probabilities; implicit-reward accuracy instead compares the reference-relative
margin (delta). Both give ties half credit. The two metrics are distinct.

KL monitoring is the exact categorical KL(policy || reference) averaged over
response/EOS token contexts from both oracle candidates, not a sampled-policy
rollout KL or a sequence-level KL estimate. Tiny negative roundoff is clipped
to zero. This is a diagnostic, not an additional penalty in the objective.
Report absolute chosen/rejected log probabilities, DPO loss, per-task accuracy
and independent greedy instruction performance to catch degradation.

## Reproduce

Run the baseline and full SFT commands shown in the README, then:

```bash
llm-align-dpo --sft checkpoints/sft/sft-full.pt --steps 200 --batch 16 \
  --lr 0.0003 --beta 0.1 --seed 7 --eval-every 20 \
  --checkpoint checkpoints/dpo.pt --output results/dpo.json
```

The report includes dataset hashes, checkpoint fingerprint, workload,
validation curve, actual timing, cache size and independent instruction metrics.
Timing excludes reference-cache construction and validation/evaluation.
The checkpoint is model-only (no optimizer resume) and compatible with the
existing decoder loader. Only load trusted checkpoint files.

## Observed outcome (one CPU run, seed 7)

Validation selected step 60 of 200 (validation DPO loss 0.68703).
On 54 test pairs, raw ranking accuracy rose from 22/54 (40.74%) to 24/54
(44.44%), but implicit-reward accuracy fell from a tie baseline of 50%
to 26/54 (48.15%). Held-out loss worsened from 0.69315 to 0.73884.
Mean chosen log probability declined from -11.6682 to -17.2352, and mean
rejected log probability declined from -11.4424 to -16.4637.
Teacher-forced KL per token was 1.19695 nats. Independent test instruction NLL
rose from 2.71588 to 4.01163; exact match remained 0/27. Training throughput
was 486 pairs/s on one CPU thread.

This negative result indicates that the validation-selected policy did not
generalize to the held-out instructions. The small synthetic corpus, tiny
initial policy and single seed limit interpretation; 54 pairs share 27
prompts. The model is not a reliable instruction follower, and these results
do not establish a general comparison of DPO and SFT. A follow-up experiment
should use stronger SFT, richer data, multiple seeds, and validation-only
beta/learning-rate sweeps. The reported test results were not used for tuning.

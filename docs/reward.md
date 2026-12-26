# Preference learning and reward modeling

## Data and split contract

The deterministic instruction generator from SFT yields 126 training, 27
validation and 27 test prompts. For each prompt, its exact gold response is
preferred over two distinct, incorrect responses: one character is changed in
the first negative and every character in the second (for one-character answers
these both change one character). The character class and byte length are
matched to the gold response; numerical negatives avoid leading zeros. This
removes length and casing as direct label shortcuts, but does not rule out other
synthetic artifacts. There are 252/54/54 pairs. Keep the data seed identical to
the SFT run so that all pairs for a prompt remain in its original split.
The report stores hashes of the exact ordered pairs for reproducibility.

These are algorithmically labeled correctness preferences, not human preference
data. No paid model or API is involved. The reward model sees candidate
completions, not a hidden correct-answer field.

## Architecture and objective

The scalar reward model copies the token/position embeddings, Transformer
blocks and final normalization from the selected full-SFT checkpoint (the merged
LoRA checkpoint is also compatible). It replaces the vocabulary projection with
a randomly initialized bias-free linear scalar head. All reward-model
parameters are trainable; source tensors remain unchanged. Score the hidden
state at the actual EOS position, not padding or the final padded position.
Overlength input is rejected rather than truncated.

For chosen and rejected scalar rewards r+ and r-, Bradley–Terry models
the pairwise preference probability as sigmoid(r+ - r-), minimizing

    mean(softplus(r- - r+))

This stable formulation avoids explicitly taking the logarithm of a sigmoid.
The loss uses relative scores, not absolute reward values, so the scalar reward
is not a calibrated universal utility or probability. AdamW and gradient
clipping train the copied model. Validation pairwise NLL selects the checkpoint
(including step zero); the held-out test is evaluated only after selection.

## Reproduce

Run the baseline and SFT commands in the README, followed by:

```bash
llm-align-reward --sft checkpoints/sft/sft-full.pt --steps 200 --batch 16 \
  --seed 7 --lr 0.001 --eval-every 20 --checkpoint checkpoints/reward.pt \
  --output results/reward.json
```

The standalone reward checkpoint stores its format, configuration, weights,
source fingerprint, selected step and data seed. The reward loader rejects
incorrect checkpoint kinds and strictly restores model tensors; only load
trusted model files. Reload logits are tested for exact agreement on the
validation sample. This checkpoint is intended for later PPO/GRPO experiments,
not an implemented policy optimizer.

## Evaluation

The report includes ranking accuracy (ties get half credit), pairwise NLL,
mean chosen-minus-rejected margin, Brier score on pairwise preference
probabilities, test counts by task and negative corruption, validation curves,
training throughput and source/reload checks. A constant-score baseline has
0.5 accuracy and NLL ln(2); initial random-head metrics provide a second
reference. The Brier score is a descriptive metric, not a calibration guarantee.
Timing excludes validation and checkpoint I/O.

A single synthetic seed and a tiny model are insufficient to demonstrate
human-preference alignment, general reward robustness, or resistance to reward
hacking. Accuracy is measured on oracle-generated preference pairs, not sampled
policy outputs; both candidates are constrained to the same length and class.
Future work will test policy-generated and out-of-distribution responses,
multiple seeds, and reward exploitation. The reward model is not a substitute
for a ground-truth task evaluator.

## Observed result (seed 7)

The best validation NLL was 0.69163 at step 20. Test ranking accuracy fell
from 30/54 (55.56%) before training to 24/54 (44.44%) after checkpoint
selection (constant-score reference 50%). Test NLL rose from 0.69293 to
0.69449. By task, the selected model scores addition 9/18, reversal 8/18
and uppercase 7/18. It scores one-character negatives 14/27 and all-character
negatives 10/27. These correlated pairs arise from only 27 prompts, so this
single run should not be interpreted as a statistically significant comparison.
We report it unchanged rather than selecting a different configuration from
test results. The reward model is a working experiment, not a reliable judge.

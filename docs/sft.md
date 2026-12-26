# Supervised fine-tuning and low-rank adaptation

## Objective

For an instruction prompt and target response, train the causal decoder on the
negative log-likelihood of the response tokens, including EOS. Prompt and
padding positions are excluded by the label mask. Full SFT updates all decoder
parameters; LoRA updates only the newly attached low-rank matrices.

For each linear layer with frozen weight W (output × input), LoRA computes

    y = W x + b + (alpha / rank) B A x

where A has shape (rank, input) and B (output, rank). A is initialized using
Kaiming uniform and B to zero, ensuring the initial output is unchanged.
Adapters target all decoder linear layers, including the vocabulary projection.
Embeddings, normalization parameters, original linear weights and biases remain
frozen. No quantization is implemented.

## Reproduce

Follow the README installation and baseline commands, then run:

```bash
llm-align-sft --base checkpoints/base.pt --steps 200 --batch 8 \
  --rank 8 --alpha 16 --learning-rate 0.003 --seed 7 --eval-every 20 \
  --output-dir checkpoints/sft --output results/sft.json
```

The two arms are deep copies of the same base model, with the same sampled
training-example order and number of steps. The 126/27/27 train/validation/test
instruction examples are disjoint by task input. The best response-only
validation NLL (including step zero) determines the checkpoint for each arm.
Test NLL averages response-token losses, and exact match compares decoded
greedy completions with the expected string; it is not a separate EOS-compliance
metric. All optimization is local and uses AdamW with gradient clipping.

## Checkpoints and invariants

- `sft-full.pt`: selected full model, format compatible with the baseline loader.
- `lora-adapter.pt`: adapter tensors, rank/alpha and SHA-256 fingerprint of the
  original model tensors. Loading rejects a different base.
- `sft-lora-merged.pt`: standalone decoder with the low-rank updates folded into
  its linear weights, compatible with the baseline loader for subsequent stages.

Reloading an adapter against the original base must preserve logits exactly;
merging must preserve logits within floating-point tolerance. The reference
experiment measured maximum absolute merge discrepancy 4.77e-6, and the base
fingerprint was unchanged. Model files contain no optimizer-resume state. Load
only trusted checkpoints; generated checkpoints are not committed.

## Interpret the benchmark

The reference JSON records model configuration, base fingerprint, environment,
hyperparameters, per-step training loss, validation curves, test task counts,
parameter/gradient/optimizer tensor payloads, checkpoint sizes and training
throughput. Tensor payloads count actual tensors after the last training step
and exclude activations, allocator overhead, Python objects and peak RSS.
Training time excludes validation and evaluation, and is a single CPU run.

This is a small synthetic, single-seed comparison using equal learning rates
and step budgets, not a tuned head-to-head or a foundation-model quality study.
The lower test NLL for both variants does not translate into exact-match
success. Future work should improve training data and add multiple seeds,
rank/learning-rate sweeps chosen on validation data, and stronger evaluation.

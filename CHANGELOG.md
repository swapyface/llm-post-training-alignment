# Changelog

## 1.0.0

- Added one-command smoke/reference presets for the complete experiment.
- Added SHA-256 artifact manifest and verification, overwrite protection.
- Added CPU serial/batched decoding and training operator profiling.
- Added non-root CPU Dockerfile and end-to-end CI.
- Consolidated architecture, reproducibility and benchmark documentation.
- Reference reproduction matches all six v0.7 selected policy fingerprints
  and evaluation contents; negative model-quality results remain documented.

## 0.7.0

Unified comparative evaluation, per-task failures, paired bootstrap intervals,
reward perturbations and best-of-N proxy-misspecification experiments.

## 0.6.0

Critic-free GRPO, within-prompt normalization, reference KL estimator, matched
PPO/GRPO rollout-budget and tensor-payload comparisons.

## 0.5.0

Online PPO with actor-critic, GAE, masked clipped updates, validation
selection, oracle and optional learned rewards.

## 0.4.0

Direct preference optimization, frozen SFT reference, response-only sequence
scoring and teacher-forced KL monitoring.

## 0.3.0

Grouped preference data, Bradley–Terry reward modeling, checkpoint reload
and held-out preference diagnostics.

## 0.2.0

Full SFT and LoRA, adapter fingerprints, reload and merge validation,
matched-batch comparison.

## 0.1.0

Byte tokenizer, causal Transformer, deterministic synthetic splits and
pre-alignment baseline.

# Architecture and design contracts

![System overview](architecture.svg)

Full SFT and LoRA are separate branches. DPO, PPO and GRPO each start independently from SFT rather than a sequential algorithm chain. PPO/GRPO use correctness proxy reward by default and optionally a learned reward. Held-out evaluation includes baseline, SFT, LoRA and online policies; validation selection is separate from final test reporting.

The README diagram shows independent policy branches rather than a sequential
DPO -> PPO -> GRPO chain. The framework deliberately keeps orchestration small.

| Layer | Modules | Contract |
| --- | --- | --- |
| Data | data, preferences | Byte vocabulary with dedicated BOS/EOS/PAD; prompt groups split deterministically before preference generation. |
| Model | model, baseline | Causal decoder, shared training/evaluation configuration, response masks. |
| Adaptation | sft, lora | Matched full/low-rank training; adapter-only state bound to base fingerprint. |
| Preference | reward, dpo | Scalar EOS pooling; stable pairwise losses; DPO uses frozen SFT. |
| Online RL | rollout, ppo, grpo | Legal action distribution; terminate EOS or cap; update from fresh on-policy rollouts; explicit oracle/learned reward mode. |
| Measurement | evaluation, rl_metrics, profiling | Read-only weight checks, independent correctness metrics, explicit tensor accounting, equivalent-action latency experiments. |
| Orchestration | pipeline | Fresh run directory, preset workload and seed, model-only checkpoints, JSON reports, manifest verification. |

## Invariants and safeguards

- Every algorithm trains only on training prompts. Validation selects model
  checkpoints, including the unmodified initial policy. Test results are
  reporting-only, not a basis for tuning. The base corpus is separate neutral
  synthetic text.
- The single seed controls data splits; callers running individual commands must
  keep the same data seed. The pipeline passes it consistently.
- SFT/DPO response labels mask prompt and padding and include EOS. Online RL
  optimizes only sampled legal response actions; padding and prompt positions
  are excluded. Truncated episodes do not receive exact-match credit.
- Reward values are uncalibrated. The default oracle proxy is constructed
  correctness, not human feedback. Learnable reward can fail; compare with
  strict correctness and inspect the reward audit.
- DPO, PPO, GRPO freeze the reference; training checks fingerprints and
  checkpoint reloads. Selected model-only checkpoints omit optimizer/critic
  state and are not resumable training snapshots.
- Manifest SHA-256 verifies recorded file integrity, not authenticity. Only
  load trusted files. The training process never uses external model downloads
  or network API calls; dependency installation requires package access.

## Deliberate trade-offs

The implementation favors readable CPU reference objectives over scale.
Rollouts use batched decoding without KV caching, SFT and preference training
use small plain PyTorch batches, online RL uses full-batch updates, and
profiling measures real latency without claiming peak memory. These decisions
keep the full workflow practical for experimentation and reproducibility.

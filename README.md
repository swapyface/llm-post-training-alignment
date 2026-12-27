# LLM Post-Training & Alignment Framework

[![CI](https://github.com/swapyface/llm-post-training-alignment/actions/workflows/ci.yml/badge.svg)](https://github.com/swapyface/llm-post-training-alignment/actions/workflows/ci.yml)

A CPU-first PyTorch research sandbox for implementing and comparing language-model
post-training algorithms from first principles. It covers supervised fine-tuning,
LoRA, preference reward modeling, DPO, PPO, GRPO, and reward-misspecification audits,
with a reproducible workflow from a small causal decoder to comparative evaluation.

**v1.0 — Educational reference implementation.** The framework deliberately uses
a tiny synthetic model and oracle-labeled tasks, not a pretrained foundation model
or human-feedback dataset. The reported experiments do not establish production
quality or general-purpose alignment: all six evaluated policies score zero
strict exact matches on the held-out instructions. Negative outcomes are retained.

## Quick start

Python 3.11 or 3.12; CPU-only PyTorch 2.5.1. No GPU, external model or paid API.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
llm-align-run --output-dir results/smoke --preset smoke
llm-align-run --output-dir results/smoke --verify-only
python -m unittest discover -s tests -v
```

Run the reference workload instead of the smoke workload:

```bash
llm-align-run --output-dir results/reference --preset reference
```

The single command trains the baseline, SFT and LoRA, reward model, DPO, PPO
and GRPO; evaluates all selected policies; profiles serial and batched decoding;
and writes JSON reports, model checkpoints and a SHA-256 artifact manifest.
It refuses to overwrite a nonempty run directory and verifies every recorded
artifact on completion. Smoke verifies wiring, not model quality.

### Docker

```bash
docker build -t llm-alignment:1.0 .
mkdir -p artifacts
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/artifacts:/work/artifacts" llm-alignment:1.0 \
  --output-dir /work/artifacts/smoke --preset smoke
```

The image defaults to a non-root user, CPU PyTorch and smoke execution.
Run the container without a volume for a disposable smoke test.
See [reproducibility and release notes](docs/reproducibility.md) for all commands,
checkpoint layout and measurement limits.

## Architecture

![LLM post-training & alignment — system overview](docs/architecture.svg)

Full SFT and LoRA are separate branches. DPO, PPO and GRPO each start independently from SFT rather than a sequential algorithm chain. PPO/GRPO use correctness proxy reward by default and optionally a learned reward. Held-out evaluation includes baseline, SFT, LoRA and online policies; validation selection is separate from final test reporting.

```mermaid
flowchart TD
    A[Neutral synthetic corpus] --> B[Byte-level causal decoder]
    I[Disjoint instruction data] --> C[Full SFT]
    I --> D[LoRA SFT]
    B --> C
    B --> D
    I --> P[Correctness preference pairs]
    P --> R[Scalar reward model]
    C --> R
    C --> F[Frozen SFT reference]
    P --> E[DPO]
    F --> E
    F --> G[PPO actor-critic]
    F --> H[GRPO critic-free]
    I --> O[Oracle task reward and rollouts]
    O --> G
    O --> H
    R -. Optional reward .-> G
    R -. Optional reward .-> H
    B --> V[Unified held-out evaluation]
    C --> V
    D --> V
    E --> V
    G --> V
    H --> V
    R --> V
    V --> Z[Failure audit and benchmark reports]
```

All policy branches use the same underlying decoder architecture, with
PPO/GRPO/DPO initialized from SFT independently. The reward model is optional
for the online trainers; the reference run uses a transparent oracle proxy.
See [architecture and invariants](docs/architecture.md).

## What is implemented

| Component | Implementation | Details |
| --- | --- | --- |
| Foundation | Causal Transformer, byte tokenizer, disjoint datasets | [Baseline report](benchmarks/cpu-baseline.json) |
| SFT / LoRA | Response-only objective, frozen low-rank adapters, merge/reload | [SFT](docs/sft.md) |
| Reward modeling | Bradley–Terry pair ranking, scalar EOS head | [Reward](docs/reward.md) |
| DPO | Frozen reference, cached scores, stable reference-relative preference objective | [DPO](docs/dpo.md) |
| PPO | Sampled rollouts, GAE, value head, clipped policy loss | [PPO](docs/ppo.md) |
| GRPO | Same-prompt groups, normalized rewards, critic-free loss | [GRPO](docs/grpo.md) |
| Evaluation | Held-out policy comparison, KL, bootstrap, proxy stress tests | [Evaluation](docs/evaluation.md) |
| Reproducibility | One-command pipeline, CPU profiling, manifest verification, Docker, CI | [Reproducibility](docs/reproducibility.md) |

## Reference results

All policy experiments use the same 84,576-parameter base decoder, synthetic
training data and seed 7. These are single-seed CPU results, not tuned comparisons.

| Selected policy | Held-out response NLL | Sampled oracle reward | Strict sampled exact match |
| --- | ---: | ---: | ---: |
| Base | 7.6005 | 0.01003 | 0/81 |
| Full SFT | 2.7159 | 0.05423 | 0/81 |
| LoRA | 2.7647 | 0.05350 | 0/81 |
| DPO | 4.0116 | 0.05247 | 0/81 |
| PPO | 2.7159 | 0.05423 | 0/81 |
| GRPO | 3.0355 | 0.04743 | 0/81 |

PPO selected iteration zero, so the PPO checkpoint is identical to SFT.
GRPO improved validation reward but did not improve held-out greedy performance.
The learned reward model was below chance on preference pairs and preferred
repeated wrong answers to gold for 17/27 prompts. Learned best-of-16 selection
found zero exact matches; an oracle with the correct answers found two within
the same candidate pool. The latter is not a deployable policy.

**Engineering measurements:**

- LoRA trained 14,744 parameters rather than 84,576 (82.6% fewer).
- PPO and GRPO ran 960 online rollouts per method; GRPO's counted tensor payload
  was 0.14% smaller in the tiny shared-backbone experiment, not peak memory.
- Batched greedy generation: 19.52 ms median versus 41.30 ms serial for
  16 validation prompts, **2.12x** speedup with identical action sequences.
- The fresh v1.0 reference run reproduced all six policy fingerprints and
  evaluation metrics from v0.7 and verified all 17 recorded artifacts.

[Raw profile](benchmarks/profile-cpu-reference.json) ·
[End-to-end reproduction record](benchmarks/pipeline-reference.json) ·
[Unified evaluation](benchmarks/evaluation-cpu-reference.json) ·
[Historical milestone benchmark details](docs/milestone-benchmarks.md)

## Repository map

```text
src/llm_alignment/   decoder, objectives, rollout engine, evaluation, pipeline
tests/               correctness, invariants, and end-to-end tests
benchmarks/          measured CPU JSON reports (no model weights)
docs/                algorithms, experiments, architecture and reproduction
.github/workflows/   Python CPU matrix and container smoke checks
Dockerfile           CPU-only non-root runtime
```

Standalone commands: llm-align-baseline, llm-align-sft, llm-align-reward,
llm-align-dpo, llm-align-ppo, llm-align-grpo, llm-align-eval, llm-align-profile.
Each accepts --help. Generated checkpoints are model-only (not optimizer
resume state) and ignored by Git; load only trusted files.

## Scope and next research steps

The software implements the algorithmic learning objectives, not a competitive
trained LLM. Larger data and models, stronger evaluation, multiple training
seeds, and validation-only hyperparameter sweeps are necessary before claiming
a quality improvement. No quantization, distributed training, production
serving or human-feedback dataset is implemented. CPU timings are hardware-
and workload-dependent; tensor accounting is not peak RSS or GPU memory.

See [CHANGELOG](CHANGELOG.md) for the milestone history.

## Benchmark visualization and demonstration

![Measured benchmark chart](docs/benchmark-chart.svg)

Source: [benchmarks/evaluation-cpu-reference.json](benchmarks/evaluation-cpu-reference.json). Synthetic held-out tasks; strict exact match was 0/81 for every policy.

[Watch the short demonstration / benchmark walkthrough](docs/demo.mp4). See [demonstration notes](docs/demo.md) for reproduction and scope.

[Security policy](SECURITY.md) · [Contributing](CONTRIBUTING.md)

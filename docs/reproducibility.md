# Reproduction, profiling, and release

## Complete runs

From a clean checkout, install CPU PyTorch 2.5.1 and the package as in the README.
Use a fresh output directory for every run.

```bash
llm-align-run --output-dir results/smoke --preset smoke
llm-align-run --output-dir results/reference --preset reference
llm-align-run --output-dir results/reference --verify-only
```

Both presets train all stages using fixed seed 7 and one CPU thread by default.
The smoke preset uses fewer training iterations and candidates. Reference
uses exactly the milestone workloads: 60 base steps; 200 SFT, reward and DPO
steps each; 60 PPO and GRPO rollout iterations each with 16 completions and
two epochs. The reward and DPO stages use the full-SFT checkpoint; PPO and
GRPO start from that same SFT independently. The learned reward is evaluated
but not used for online optimization in the reference preset.
Set --seed and --threads to run a distinct experiment.

The directory receives 17 recorded artifacts: 9 JSON stage/comparison
reports and 8 model/adapter checkpoints. The manifest itself is written
atomically after all stages complete and verified before success is returned.
Failed or interrupted directories are retained for diagnosis; use another
directory to retry. Verification checks recorded path containment, byte size
and SHA-256, not extra files or cryptographic authenticity. Checkpoint files
and timing reports can have different serialized hashes across runs even
when model tensor fingerprints match.

## CPU profiling

```bash
llm-align-profile --sft results/reference/sft/sft-full.pt --batch 16 \
  --repeats 20 --warmup 3 --output results/profile-only.json
```

The profiler benchmarks serial one-prompt-at-a-time versus batched greedy
decode on identical validation prompts and an eight-action cap. It first
requires identical token trajectories, then measures wall-clock timings
with warmup, median and nearest-rank p95 across 20 repeats. Completions/s
is batch size divided by median batch latency, not a streaming metric.
It also captures PyTorch CPU operator self-time during one separate
response-loss forward/backward pass. Source weights are unchanged.
No GPU, peak RSS or activation-memory claim is made.

| Metric | Serial | Batched |
| --- | ---: | ---: |
| Median 16-prompt latency | 41.30 ms | 19.52 ms |
| p95 latency | 49.81 ms | 24.04 ms |

The observed median speedup was 2.12x. Timings are one machine's workload
measurements and can differ with CPU load or environment. The reference
pipeline's measured sum of stage wall times was 41.08 seconds; this excludes
package installation and some orchestration overhead. All 17 file checks
passed and six model fingerprints plus the evaluation contents (excluding
environment metadata) match the earlier v0.7 benchmark.

## Container

Build and run the Dockerfile as shown in the README. It installs PyTorch
2.5.1 CPU, installs the package from local source and invokes the smoke
pipeline as a non-root user. The base image is Python 3.12 slim, not
digest-pinned; this is not a bit-for-bit image reproducibility guarantee.
For persistent artifacts mount a host directory and set an appropriate
UID/GID on Linux/macOS as shown; ensure the host directory is empty or use
a new child. For Windows use an appropriate mount path and permissions.
The container executes locally; no inference server or network port opens.
CI includes a Docker build and execution job in addition to installed
Python 3.11/3.12 smoke runs.

## Release checklist

- Package version 1.0.0 and milestone history.
- Source code and docs; local/CI correctness tests.
- Reference reports with measured outcomes and limitations.
- Reproducible preset, verified artifacts and container smoke.
- Generated models, credentials, local run paths and personal career
  information are not committed.
- Tag and public release are separate from merging code. Review repository
  visibility, license and release notes before publishing. Do not upload
  locally generated checkpoints or claim human-alignment quality.

Suggested release notes: see CHANGELOG.md in the repository root.

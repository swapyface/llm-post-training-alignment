# LLM Post-Training & Alignment Framework

A CPU-first experimental PyTorch framework for studying instruction tuning, preference learning and alignment. v0.2 includes a deterministic causal-decoder baseline, supervised fine-tuning (SFT), and low-rank adaptation (LoRA) implemented directly in PyTorch. It is not a pretrained general-purpose LLM. Preference learning and reinforcement learning are planned.

## Run

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
llm-align-baseline --steps 60 --checkpoint checkpoints/base.pt --output results/baseline.json
llm-align-sft --base checkpoints/base.pt --steps 200 --batch 8 --eval-every 20 --output-dir checkpoints/sft --output results/sft.json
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

## Roadmap

| Milestone | Scope |
| --- | --- |
| v0.1 | Foundation and pre-alignment baseline (implemented) |
| v0.2 | Supervised fine-tuning and LoRA (implemented) |
| v0.3 | Preferences and reward modeling |
| v0.4 | DPO |
| v0.5 | PPO |
| v0.6 | GRPO |
| v0.7 | Comparative evaluation and reward hacking experiments |
| v1.0 | Profiling, Docker, CI and documentation |

No external model, paid API or GPU required for v0.1–v0.2.

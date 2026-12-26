# LLM Post-Training & Alignment Framework

A CPU-first experimental PyTorch framework for studying instruction tuning, preference learning and alignment. v0.1 implements the deterministic synthetic foundation: a small causal decoder, disjoint instruction splits, response-only labels, baseline next-token training and an explicit pre-alignment evaluation. It is not a pretrained general-purpose LLM. Later milestones are planned, not implemented.

## Run

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
llm-align-baseline --steps 60 --checkpoint checkpoints/base.pt --output results/baseline.json
```

## Technical design

- Byte tokenizer with separate BOS, EOS and padding tokens.
- Causal decoder-only Transformer using PyTorch scaled dot-product attention.
- Deterministic neutral-text training corpus and separate validation records.
- Synthetic instruction tasks: addition, string reversal and uppercase conversion; split input values before building examples.
- Next-token response masking, including EOS, excludes prompt and padding from instruction objective.
- Base-model held-out NLL, instruction-test response-token NLL, greedy exact match, and per-task counts.
- Versioned model-only checkpoint; no optimizer-resume claim. Use only trusted checkpoints.

The base model trains on neutral synthetic text, not the instruction split. The test metrics are a deliberately low-capability reference, not evidence of general reasoning or instruction following. Future SFT will train only on the instruction training split and use validation for model selection. Synthetic tasks and CPU timing are not comparable to pretrained foundation-model benchmarks.

## Measured CPU reference

[Raw benchmark](benchmarks/cpu-baseline.json): 84,576 parameters, 60 optimization steps, batch 8, context 64, one CPU thread.

| Metric | Observed |
| --- | ---: |
| Initial held-out neutral-text NLL | 5.57159 |
| Final held-out neutral-text NLL | 0.77310 |
| Training throughput | 37,223 tokens/s |
| Pre-alignment instruction response NLL | 7.60052 |
| Instruction test exact match | 0 / 27 |

This deliberately weak pre-alignment baseline learns the neutral corpus but does not solve held-out instructions. Later milestones compare aligned models against this reference on the same test data; do not tune on the test set. Timing is a single CPU observation.

## Roadmap

| Milestone | Scope |
| --- | --- |
| v0.1 | Foundation and pre-alignment baseline |
| v0.2 | Supervised fine-tuning and LoRA |
| v0.3 | Preferences and reward modeling |
| v0.4 | DPO |
| v0.5 | PPO |
| v0.6 | GRPO |
| v0.7 | Comparative evaluation and reward hacking experiments |
| v1.0 | Profiling, Docker, CI and documentation |

No external model, paid API or GPU required for v0.1.

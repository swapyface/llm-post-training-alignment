"""Train a tiny synthetic base model and measure pre-alignment task performance."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import torch
from torch.nn import functional as F

from .data import BOS, EOS, CorpusBatches, base_corpus, corpus_hash, decode, encode, instruction_batch, instruction_splits
from .model import Decoder, ModelConfig


def loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)


@torch.no_grad()
def corpus_eval(model, batch, seed):
    data = CorpusBatches(base_corpus("validation"), model.cfg.context, seed)
    model.eval()
    values = [loss(model(x), y).item() for x, y in (data.batch(batch) for _ in range(4))]
    model.train()
    return sum(values) / len(values)


@torch.no_grad()
def generate(model, prompt, max_new=8):
    tokens = [BOS] + encode(prompt)
    produced = []
    for _ in range(max_new):
        if len(tokens) >= model.cfg.context:
            break
        token = model(torch.tensor([tokens]))[0, -1].argmax().item()
        if token == EOS:
            break
        produced.append(token)
        tokens.append(token)
    return decode(produced)


@torch.no_grad()
def instruction_eval(model, examples):
    model.eval()
    x, y = instruction_batch(examples, model.cfg.context)
    nll = loss(model(x), y).item()
    scores = {}
    for ex in examples:
        matched = generate(model, ex.prompt) == ex.response
        hit, total = scores.get(ex.task, (0, 0))
        scores[ex.task] = (hit + int(matched), total + 1)
    model.train()
    return {"response_token_nll": nll, "exact_match": sum(v[0] for v in scores.values()) / len(examples),
            "examples": len(examples), "by_task": {k: {"correct": a, "total": b} for k, (a, b) in scores.items()}}


def load_model(path):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    model = Decoder(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"], strict=True)
    return model


def run(cfg, *, steps=60, batch=8, seed=7, threads=1, checkpoint=None):
    if min(steps, batch, threads) <= 0 or cfg.context < 64:
        raise ValueError("positive steps/batch/threads; instruction baseline requires context >= 64")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = Decoder(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    data = CorpusBatches(base_corpus("train"), cfg.context, seed + 1)
    splits = instruction_splits(seed)
    before = corpus_eval(model, batch, seed + 2)
    losses = []
    started = time.perf_counter()
    for _ in range(steps):
        x, y = data.batch(batch)
        opt.zero_grad(set_to_none=True)
        value = loss(model(x), y)
        if not torch.isfinite(value):
            raise FloatingPointError("nonfinite loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(value.item())
    elapsed = time.perf_counter() - started
    after = corpus_eval(model, batch, seed + 2)
    task_metrics = instruction_eval(model, splits["test"])
    if checkpoint:
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format_version": 1, "model_config": asdict(cfg), "model_state": model.state_dict(),
                    "seed": seed, "steps": steps}, checkpoint)
    return {"schema_version": 1, "model": asdict(cfg), "parameters": sum(p.numel() for p in model.parameters()),
            "workload": {"steps": steps, "batch": batch, "seed": seed, "threads": threads,
                         "train_sha256": corpus_hash(base_corpus("train")),
                         "validation_sha256": corpus_hash(base_corpus("validation")),
                         "instruction_split_sizes": {k: len(v) for k, v in splits.items()}},
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__)},
            "metrics": {"initial_validation_nll": before, "final_validation_nll": after,
                        "training_loss": losses, "tokens_per_second": steps * batch * cfg.context / elapsed,
                        "pre_alignment_test": task_metrics}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("steps", 60), ("batch", 8), ("seed", 7), ("threads", 1),
                          ("context", 64), ("width", 48), ("heads", 4), ("layers", 2)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = run(ModelConfig(a.context, a.width, a.heads, a.layers), steps=a.steps, batch=a.batch,
                 seed=a.seed, threads=a.threads, checkpoint=a.checkpoint)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()

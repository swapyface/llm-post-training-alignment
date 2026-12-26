"""Matched full SFT and LoRA experiments; selection on validation NLL only."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import platform
import random
import tempfile
import time

import torch

from .baseline import load_model, loss, instruction_eval
from .data import instruction_batch, instruction_splits
from .lora import attach_lora, fingerprint, save_adapter, load_adapter, merge_lora


def _bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def payload(model, optimizer):
    params = list(model.parameters())
    return {"parameter_bytes": _bytes(params),
            "gradient_bytes": _bytes(p.grad for p in params if p.grad is not None),
            "optimizer_tensor_bytes": _bytes(v for s in optimizer.state.values()
                                               for v in s.values() if isinstance(v, torch.Tensor))}


def _validation(model, examples):
    model.eval()
    with torch.no_grad():
        x, y = instruction_batch(examples, model.cfg.context)
        value = loss(model(x), y).item()
    model.train()
    return value


def train_variant(base, splits, *, mode, steps, batch, learning_rate, seed, rank, alpha, eval_every):
    torch.manual_seed(seed)
    model = copy.deepcopy(base)
    if mode == "lora":
        attach_lora(model, rank, alpha)
    elif mode != "full":
        raise ValueError("mode must be full or lora")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    rng = random.Random(seed)
    train = splits["train"]
    validation = splits["validation"]
    best_nll = _validation(model, validation)
    best = copy.deepcopy(model.state_dict())
    best_step = 0
    losses, curve = [], [{"step": 0, "nll": best_nll}]
    elapsed = 0.0
    for step in range(1, steps + 1):
        started = time.perf_counter()
        x, y = instruction_batch([train[rng.randrange(len(train))] for _ in range(batch)], model.cfg.context)
        optimizer.zero_grad(set_to_none=True)
        value = loss(model(x), y)
        if not torch.isfinite(value):
            raise FloatingPointError("nonfinite training loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(value.item())
        elapsed += time.perf_counter() - started
        if step % eval_every == 0 or step == steps:
            nll = _validation(model, validation)
            curve.append({"step": step, "nll": nll})
            if nll < best_nll:
                best_nll, best_step = nll, step
                best = copy.deepcopy(model.state_dict())
    memory = payload(model, optimizer)
    model.load_state_dict(best)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable)
    metrics = {"total_parameters": all_params, "trainable_parameters": trainable_count,
               "trainable_fraction": trainable_count / all_params,
               "persistent_tensors": memory, "best_validation_nll": best_nll, "best_step": best_step,
               "validation_curve": curve, "training_loss": losses, "training_seconds": elapsed,
               "examples_per_second": steps * batch / elapsed,
               "test": instruction_eval(model, splits["test"])}
    return model, metrics


def compare(base, *, steps=200, batch=8, learning_rate=0.003, seed=7, rank=8, alpha=16.0,
            eval_every=20, threads=1, output_dir=None):
    if min(steps, batch, eval_every, threads) < 1 or not 0 < learning_rate < float("inf"):
        raise ValueError("invalid training settings")
    torch.set_num_threads(threads)
    splits = instruction_splits(seed)
    base_hash = fingerprint(base)
    base_metrics = instruction_eval(base, splits["test"])
    reports = {}
    opts = dict(steps=steps, batch=batch, learning_rate=learning_rate, seed=seed, rank=rank,
                alpha=alpha, eval_every=eval_every)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(output_dir) if output_dir else Path(temp)
        root.mkdir(parents=True, exist_ok=True)
        full, reports["full"] = train_variant(base, splits, mode="full", **opts)
        torch.save({"format_version": 1, "model_config": asdict(base.cfg),
                    "model_state": full.state_dict(), "base_sha256": base_hash,
                    "selection_step": reports["full"]["best_step"]}, root / "sft-full.pt")
        lora, reports["lora"] = train_variant(base, splits, mode="lora", **opts)
        path = root / "lora-adapter.pt"
        save_adapter(lora, path)
        fresh = load_adapter(copy.deepcopy(base), path)
        x, _ = instruction_batch(splits["validation"][:4], base.cfg.context)
        with torch.no_grad():
            expected = lora(x)
            torch.testing.assert_close(fresh(x), expected, rtol=0, atol=0)
            merged = merge_lora(fresh)
            actual = merged(x)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
            merge_error = (actual - expected).abs().max().item()
        torch.save({"format_version": 1, "model_config": asdict(base.cfg),
                    "model_state": merged.state_dict(), "base_sha256": base_hash,
                    "selection_step": reports["lora"]["best_step"]}, root / "sft-lora-merged.pt")
        reports["lora"]["adapter_checkpoint_bytes"] = path.stat().st_size
        reports["full"]["model_checkpoint_bytes"] = (root / "sft-full.pt").stat().st_size
    if fingerprint(base) != base_hash:
        raise AssertionError("comparison mutated base model")
    return {"schema_version": 1, "model": asdict(base.cfg), "base_sha256": base_hash,
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__)},
            "workload": {**opts, "threads": threads, "split_sizes": {k: len(v) for k, v in splits.items()}},
            "base_test": base_metrics, "variants": reports,
            "checks": {"base_unchanged": True, "adapter_reload_exact": True,
                       "merged_max_abs_logit_error": merge_error}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    for name, default in (("steps", 200), ("batch", 8), ("seed", 7), ("rank", 8),
                          ("eval-every", 20), ("threads", 1)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--learning-rate", type=float, default=0.003)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = compare(load_model(a.base), steps=a.steps, batch=a.batch, learning_rate=a.learning_rate,
                     seed=a.seed, rank=a.rank, alpha=a.alpha, eval_every=a.eval_every,
                     threads=a.threads, output_dir=a.output_dir)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()

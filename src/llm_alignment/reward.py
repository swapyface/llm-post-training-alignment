"""Train a scalar reward model with the Bradley–Terry pairwise objective."""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from .baseline import load_model
from .data import EOS
from .lora import fingerprint
from .model import Decoder, ModelConfig
from .preferences import dataset_hash, pair_batch, preference_splits


class RewardModel(nn.Module):
    """Reuse an SFT decoder backbone, replacing its vocabulary head."""
    def __init__(self, source):
        super().__init__()
        self.cfg = source.cfg
        self.token = copy.deepcopy(source.token)
        self.position = copy.deepcopy(source.position)
        self.blocks = copy.deepcopy(source.blocks)
        self.norm = copy.deepcopy(source.norm)
        self.head = nn.Linear(self.cfg.width, 1, bias=False)
        nn.init.normal_(self.head.weight, std=0.02)

    def forward(self, tokens, ends):
        if tokens.ndim != 2 or tokens.dtype != torch.long or not 0 < tokens.shape[1] <= self.cfg.context:
            raise ValueError("invalid reward tokens")
        if ends.shape != (tokens.shape[0],) or ends.dtype != torch.long:
            raise ValueError("invalid EOS positions")
        if (ends < 0).any() or (ends >= tokens.shape[1]).any():
            raise ValueError("EOS position out of bounds")
        if not (tokens[torch.arange(tokens.shape[0], device=tokens.device), ends] == EOS).all():
            raise ValueError("reward must pool at EOS")
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        h = self.norm(self.blocks(x))
        return self.head(h[torch.arange(tokens.shape[0], device=tokens.device), ends]).squeeze(-1)


def ranking_loss(chosen, rejected):
    if chosen.shape != rejected.shape or chosen.numel() == 0:
        raise ValueError("empty or mismatched reward scores")
    return F.softplus(rejected - chosen).mean()


def score_pairs(model, pairs):
    (cx, ce), (rx, re) = pair_batch(pairs, model.cfg.context)
    n = len(pairs)
    return model(torch.cat([cx, rx]), torch.cat([ce, re])).split(n)


@torch.no_grad()
def evaluate(model, pairs, batch=32):
    if not pairs or batch < 1:
        raise ValueError("nonempty eval pairs and positive batch required")
    was_training = model.training
    model.eval()
    gaps = []
    for start in range(0, len(pairs), batch):
        chosen, rejected = score_pairs(model, pairs[start:start+batch])
        gaps.append(chosen - rejected)
    gap = torch.cat(gaps)
    if not torch.isfinite(gap).all():
        raise FloatingPointError("nonfinite evaluation reward")
    correct = (gap > 0).float() + .5 * (gap == 0).float()
    def group(field):
        return {k: {"accuracy": correct[indices].mean().item(), "pairs": len(indices)}
                for k in sorted({getattr(p, field) for p in pairs})
                for indices in [[i for i,p in enumerate(pairs) if getattr(p, field) == k]]}
    result = {"pairs": len(pairs), "accuracy": correct.mean().item(),
              "pairwise_nll": F.softplus(-gap).mean().item(),
              "mean_margin": gap.mean().item(), "ties": (gap == 0).sum().item(),
              "brier": (1-gap.sigmoid()).square().mean().item(),
              "by_task": group("task"), "by_corruption": group("corruption")}
    model.train(was_training)
    return result


def save_reward(model, path, source_hash, seed, step):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "kind": "scalar_reward", "model_config": asdict(model.cfg),
                "model_state": model.state_dict(), "source_sha256": source_hash,
                "data_seed": seed, "selection_step": step}, path)


def load_reward(path):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if ckpt.get("format_version") != 1 or ckpt.get("kind") != "scalar_reward":
        raise ValueError("unsupported reward checkpoint")
    model = RewardModel(Decoder(ModelConfig(**ckpt["model_config"])))
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model.eval()


def run(source, *, steps=200, batch=16, lr=0.001, seed=7, eval_every=20, threads=1,
        checkpoint=None):
    if min(steps, batch, eval_every, threads) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("invalid training configuration")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    data = preference_splits(seed)
    source_hash = fingerprint(source)
    model = RewardModel(source)
    initial = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    val = evaluate(model, data["validation"])
    best_loss, best_step, best = val["pairwise_nll"], 0, copy.deepcopy(model.state_dict())
    curve, losses, elapsed = [{"step": 0, **val}], [], 0.
    for step in range(1, steps+1):
        started = time.perf_counter()
        pairs = rng.choices(data["train"], k=batch)
        optimizer.zero_grad(set_to_none=True)
        loss = ranking_loss(*score_pairs(model, pairs))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        elapsed += time.perf_counter() - started
        if step % eval_every == 0 or step == steps:
            val = evaluate(model, data["validation"])
            curve.append({"step": step, **val})
            if val["pairwise_nll"] < best_loss:
                best_loss, best_step, best = val["pairwise_nll"], step, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval()
    if checkpoint:
        save_reward(model, checkpoint, source_hash, seed, best_step)
        restored = load_reward(checkpoint)
        with torch.no_grad():
            for a,b in zip(score_pairs(model, data["validation"][:4]),
                           score_pairs(restored, data["validation"][:4])):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
    if fingerprint(source) != source_hash:
        raise AssertionError("reward training mutated source")
    return {"schema_version": 1, "model": asdict(source.cfg), "source_sha256": source_hash,
            "parameters": sum(p.numel() for p in model.parameters()),
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__)},
            "workload": {"steps": steps, "batch": batch, "lr": lr, "seed": seed,
                         "eval_every": eval_every, "threads": threads,
                         "split_sizes": {k: len(v) for k,v in data.items()},
                         "split_sha256": {k: dataset_hash(v) for k,v in data.items()}},
            "selection": {"best_step": best_step, "validation_nll": best_loss},
            "initial_test": evaluate(initial, data["test"]), "test": evaluate(model, data["test"]),
            "validation_curve": curve, "training_loss": losses,
            "training_seconds": elapsed, "pairs_per_second": steps*batch/elapsed,
            "checks": {"source_unchanged": True, "checkpoint_reload_exact": True if checkpoint else None}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft", type=Path, required=True)
    for name, default in (("steps", 200), ("batch", 16), ("seed", 7),
                          ("eval-every", 20), ("threads", 1)):
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = run(load_model(a.sft), steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed,
                 eval_every=a.eval_every, threads=a.threads, checkpoint=a.checkpoint)
    rendered = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()

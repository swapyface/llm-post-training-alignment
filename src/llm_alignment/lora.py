"""Explicit low-rank adapters, base fingerprint checking and weight merging."""
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def fingerprint(model):
    """Hash named tensor values, shapes and dtypes, independent of pickle bytes."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(repr((name, tuple(t.shape), str(t.dtype))).encode())
        h.update(bytes(t.view(torch.uint8).flatten().tolist()))
    return h.hexdigest()


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("rank must fit the linear layer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = rank, float(alpha)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    @property
    def scale(self):
        return self.alpha / self.rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale

    @torch.no_grad()
    def merged(self):
        self.base.weight.add_(self.b @ self.a, alpha=self.scale)
        return self.base


def _targets(model):
    # All linear projections in the decoder blocks and final vocabulary head.
    return [(name, module) for name, module in model.named_modules()
            if isinstance(module, nn.Linear)]


def _replace(model, name, module):
    parent_name, _, key = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, key, module)


def attach_lora(model, rank=8, alpha=16.0):
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        raise ValueError("adapters already attached")
    targets = _targets(model)
    if not targets or type(rank) is not int or rank < 1 or any(
        rank > min(m.in_features, m.out_features) for _, m in targets
    ):
        raise ValueError("rank must fit all target projections")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    base_hash = fingerprint(model)
    model.requires_grad_(False)
    for name, module in targets:
        _replace(model, name, LoRALinear(module, rank, alpha))
    model.adapter_metadata = {"rank": rank, "alpha": float(alpha), "base_sha256": base_hash,
                              "targets": [name for name, _ in targets]}
    return model


def adapter_state(model):
    return {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()
            if parameter.requires_grad}


def save_adapter(model, path):
    if not hasattr(model, "adapter_metadata"):
        raise ValueError("model has no adapters")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "metadata": model.adapter_metadata,
                "adapter_state": adapter_state(model)}, path)


def load_adapter(base_model, path):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("format_version") != 1:
        raise ValueError("unsupported adapter format")
    meta = payload["metadata"]
    if fingerprint(base_model) != meta["base_sha256"]:
        raise ValueError("base model fingerprint mismatch")
    if [name for name, _ in _targets(base_model)] != meta["targets"]:
        raise ValueError("adapter target mismatch")
    model = attach_lora(base_model, meta["rank"], meta["alpha"])
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    state = payload["adapter_state"]
    if params.keys() != state.keys():
        raise ValueError("adapter tensor keys mismatch")
    for k, v in state.items():
        if v.shape != params[k].shape or v.dtype != params[k].dtype or not torch.isfinite(v).all():
            raise ValueError(f"invalid adapter tensor {k}")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state[k])
    return model


def merge_lora(model):
    targets = [(name, m) for name, m in model.named_modules() if isinstance(m, LoRALinear)]
    if not targets:
        raise ValueError("model has no adapters")
    for name, module in targets:
        _replace(model, name, module.merged())
    del model.adapter_metadata
    return model

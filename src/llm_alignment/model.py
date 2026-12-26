"""Small decoder-only Transformer for CPU post-training experiments."""
from dataclasses import dataclass

import torch
from torch import nn

from .data import VOCAB_SIZE


@dataclass(frozen=True)
class ModelConfig:
    context: int = 64
    width: int = 48
    heads: int = 4
    layers: int = 2

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.context, self.width, self.heads, self.layers)):
            raise ValueError("configuration values must be positive integers")
        if self.width % self.heads:
            raise ValueError("width must divide evenly into heads")


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)
        self.heads = cfg.heads
        self.head_width = cfg.width // cfg.heads
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(),
                                 nn.Linear(4 * cfg.width, cfg.width))

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, self.head_width).permute(2, 0, 3, 1, 4).unbind()
        h = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(b, t, w))
        return x + self.mlp(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(VOCAB_SIZE, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.layers)))
        self.norm = nn.LayerNorm(cfg.width)
        self.output = nn.Linear(cfg.width, VOCAB_SIZE, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def hidden(self, tokens):
        if tokens.ndim != 2 or tokens.dtype != torch.long or not 0 < tokens.shape[1] <= self.cfg.context:
            raise ValueError("expected nonempty int64 token batch with valid context")
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        return self.norm(self.blocks(x))

    def forward(self, tokens):
        return self.output(self.hidden(tokens))

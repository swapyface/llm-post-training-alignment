"""Deterministic synthetic corpus and disjoint instruction task splits."""
from dataclasses import dataclass
import hashlib
import random
import string

import torch

PAD, BOS, EOS = 256, 257, 258
VOCAB_SIZE = 259


def encode(text):
    return list(text.encode("utf-8"))


def decode(tokens):
    return bytes(t for t in tokens if 0 <= t < 256).decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Example:
    instruction: str
    response: str
    task: str

    @property
    def prompt(self):
        return f"Instruction: {self.instruction}\nResponse: "


def instruction_splits(seed=7, per_task=60):
    """Split unique input values before constructing examples; no shuffle leakage."""
    if per_task < 10 or per_task > 100:
        raise ValueError("per_task must be between 10 and 100")
    rng = random.Random(seed)
    numbers = rng.sample(range(100), per_task)
    words = set()
    while len(words) < per_task:
        words.add("".join(rng.choices(string.ascii_lowercase, k=4)))
    words = sorted(words)
    rng.shuffle(words)
    data = {
        "train": [], "validation": [], "test": []
    }
    for i, (n, word) in enumerate(zip(numbers, words)):
        split = "train" if i < int(per_task * .7) else "validation" if i < int(per_task * .85) else "test"
        data[split].extend([
            Example(f"Add 1 to {n}.", str(n + 1), "addition"),
            Example(f"Reverse {word}.", word[::-1], "reverse"),
            Example(f"Uppercase {word}.", word.upper(), "uppercase"),
        ])
    for items in data.values():
        rng.shuffle(items)
    return data


def instruction_batch(examples, context):
    """Next-token targets, with only response bytes and EOS contributing to loss."""
    xs, ys = [], []
    for ex in examples:
        prompt = [BOS] + encode(ex.prompt)
        response = encode(ex.response) + [EOS]
        complete = prompt + response
        if len(complete) - 1 > context:
            raise ValueError("example exceeds context; refusing to truncate target")
        inputs = complete[:-1]
        targets = [-100] * (len(prompt) - 1) + response
        padding = context - len(inputs)
        xs.append(inputs + [PAD] * padding)
        ys.append(targets + [-100] * padding)
    if not xs:
        raise ValueError("empty instruction batch")
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def base_corpus(split):
    if split not in ("train", "validation"):
        raise ValueError("unknown corpus split")
    # Disjoint neutral templates, no instruction-response records.
    start, end = (0, 240) if split == "train" else (240, 270)
    return "".join(f"record {i:03d}: color {['red','blue','green'][i % 3]}; value {i % 10}.\n"
                   for i in range(start, end))


def corpus_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


class CorpusBatches:
    def __init__(self, text, context, seed):
        self.ids = torch.tensor(encode(text), dtype=torch.long)
        self.context = context
        if len(self.ids) <= context:
            raise ValueError("corpus is too short")
        self.rng = torch.Generator().manual_seed(seed)

    def batch(self, size):
        starts = torch.randint(len(self.ids) - self.context, (size,), generator=self.rng)
        windows = self.ids[starts[:, None] + torch.arange(self.context + 1)]
        return windows[:, :-1], windows[:, 1:]

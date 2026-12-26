"""Synthetic correctness preferences, grouped by instruction before splitting."""
from dataclasses import asdict, dataclass
import hashlib
import json
import random
import string

import torch

from .data import BOS, EOS, PAD, encode, instruction_splits


@dataclass(frozen=True)
class Preference:
    instruction: str
    chosen: str
    rejected: str
    task: str
    corruption: str

    def __post_init__(self):
        if not self.chosen or not self.rejected or self.chosen == self.rejected:
            raise ValueError("preference requires two distinct nonempty responses")

    @property
    def prompt(self):
        return f"Instruction: {self.instruction}\nResponse: "


def preference_splits(seed=7):
    """Two wrong same-length, same-character-class candidates per gold answer.

    All pairs from a prompt remain in its original instruction split. This avoids
    leakage between SFT, reward training and downstream preference experiments.
    """
    rng = random.Random(seed + 31)
    result = {}
    for split, examples in instruction_splits(seed).items():
        pairs = []
        for ex in examples:
            alphabet = {"addition": string.digits, "uppercase": string.ascii_uppercase,
                        "reverse": string.ascii_lowercase}[ex.task]
            gold = ex.response
            # Same length, different character at exactly one position.
            idx = rng.randrange(len(gold))
            allowed = alphabet.replace(gold[idx], "")
            if idx == 0 and len(gold) > 1 and ex.task == "addition":
                allowed = allowed.replace("0", "")
            near = gold[:idx] + rng.choice(allowed) + gold[idx+1:]
            # Shift every character; avoid leading zeros and duplicate candidates.
            choices = [rng.choice(alphabet.replace(c, "").replace("0", "")
                                 if i == 0 and len(gold) > 1 and ex.task == "addition"
                                 else alphabet.replace(c, "")) for i, c in enumerate(gold)]
            far = "".join(choices)
            if far == near:
                i = 0
                allowed = alphabet.replace(gold[i], "").replace(near[i], "")
                if len(gold) > 1 and ex.task == "addition":
                    allowed = allowed.replace("0", "")
                far = rng.choice(allowed) + far[1:]
            pairs.extend([Preference(ex.instruction, gold, near, ex.task, "one_character"),
                          Preference(ex.instruction, gold, far, ex.task, "all_characters")])
        rng.shuffle(pairs)
        result[split] = pairs
    return result


def dataset_hash(pairs):
    return hashlib.sha256(json.dumps([asdict(p) for p in pairs], sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def completion_batch(prompts, responses, context):
    """Include actual EOS in reward input; right padding never enters its score."""
    if not prompts or len(prompts) != len(responses):
        raise ValueError("nonempty matching prompt and response lists required")
    rows, ends = [], []
    for prompt, response in zip(prompts, responses):
        tokens = [BOS] + encode(prompt) + encode(response) + [EOS]
        if len(tokens) > context:
            raise ValueError("completion exceeds reward context")
        ends.append(len(tokens)-1)
        rows.append(tokens + [PAD] * (context-len(tokens)))
    return torch.tensor(rows, dtype=torch.long), torch.tensor(ends, dtype=torch.long)


def pair_batch(pairs, context):
    prompts = [p.prompt for p in pairs]
    return (completion_batch(prompts, [p.chosen for p in pairs], context),
            completion_batch(prompts, [p.rejected for p in pairs], context))

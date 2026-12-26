"""Shared on-policy generation, byte-level task rewards, and response masks."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .data import BOS, EOS, PAD, encode


def action_logps(logits):
    """Only bytes and EOS are legal actions, consistently for every policy."""
    logits = logits.float().clone()
    logits[..., [BOS, PAD]] = -1e9
    return F.log_softmax(logits, dim=-1)


@dataclass
class Trajectory:
    prompt: list
    actions: list


@torch.no_grad()
def generate_batch(policy, examples, max_new, generator=None, greedy=False):
    if not examples or max_new < 1:
        raise ValueError("nonempty examples and positive max_new required")
    trajectories = [Trajectory([BOS]+encode(e.prompt), []) for e in examples]
    if any(len(t.prompt)+max_new > policy.cfg.context for t in trajectories):
        raise ValueError("rollout exceeds model context")
    for _ in range(max_new):
        live = [t for t in trajectories if not t.actions or t.actions[-1] != EOS]
        if not live:
            break
        rows = [t.prompt+t.actions for t in live]
        lengths = torch.tensor([len(r) for r in rows])
        width = int(lengths.max())
        tokens = torch.tensor([r+[PAD]*(width-len(r)) for r in rows])
        logits = policy(tokens)[torch.arange(len(rows)), lengths-1]
        logps = action_logps(logits)
        actions = logps.argmax(-1) if greedy else torch.multinomial(logps.exp(), 1, generator=generator).squeeze(1)
        for t,a in zip(live,actions.tolist()):
            t.actions.append(a)
    return trajectories


def pack(trajectories):
    """States/target actions aligned like causal LM shifting; prompt is excluded."""
    if not trajectories or any(not t.actions or not t.prompt for t in trajectories):
        raise ValueError("empty trajectories")
    width = max(len(t.prompt)+len(t.actions)-1 for t in trajectories)
    xs, ys, masks = [], [], []
    for t in trajectories:
        complete = t.prompt+t.actions
        n = len(complete)-1
        xs.append(complete[:-1]+[PAD]*(width-n))
        ys.append(complete[1:]+[0]*(width-n))
        masks.append([False]*(len(t.prompt)-1)+[True]*len(t.actions)+[False]*(width-n))
    return torch.tensor(xs),torch.tensor(ys),torch.tensor(masks,dtype=torch.bool)


def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]


def correctness(trajectory, expected):
    """Partial byte edit similarity; exact success must include terminal EOS."""
    ended=trajectory.actions[-1]==EOS
    actual=trajectory.actions[:-1] if ended else trajectory.actions
    gold=encode(expected)
    similarity=1-edit_distance(actual,gold)/max(1,len(actual),len(gold))
    return similarity*(1. if ended else .5), bool(ended and actual==gold)


@torch.no_grad()
def terminal_rewards(trajectories, examples, reward_model=None):
    if not trajectories or len(trajectories)!=len(examples):
        raise ValueError("trajectory/example count mismatch")
    scores=[correctness(t,e.response) for t,e in zip(trajectories,examples)]
    if reward_model is None:
        return torch.tensor([s[0] for s in scores]), scores
    # Learned reward consumes an EOS-terminated completion; cap-only rollouts
    # receive a synthetic EOS solely for scoring, not a policy action.
    rows=[t.prompt+t.actions+([] if t.actions[-1]==EOS else [EOS]) for t in trajectories]
    if any(len(r)>reward_model.cfg.context for r in rows):
        raise ValueError("reward completion exceeds context")
    ends=torch.tensor([len(r)-1 for r in rows])
    width=max(map(len,rows))
    x=torch.tensor([r+[PAD]*(width-len(r)) for r in rows])
    values=reward_model(x,ends)
    if not torch.isfinite(values).all():
        raise FloatingPointError("nonfinite learned reward")
    return values.detach(),scores


@torch.no_grad()
def task_eval(policy, examples, max_new, *, generator=None, greedy=True):
    trajectories=generate_batch(policy,examples,max_new,generator,greedy)
    scores=[correctness(t,e.response) for t,e in zip(trajectories,examples)]
    by_task={}
    for task in sorted({e.task for e in examples}):
        group=[s for e,s in zip(examples,scores) if e.task==task]
        by_task[task]={"examples":len(group),"exact_match":sum(s[1] for s in group)/len(group)}
    return {"examples":len(scores),"mean_oracle_reward":sum(s[0] for s in scores)/len(scores),
            "strict_exact_match":sum(s[1] for s in scores)/len(scores),
            "eos_rate":sum(t.actions[-1]==EOS for t in trajectories)/len(scores),
            "mean_length":sum(len(t.actions) for t in trajectories)/len(scores),"by_task":by_task}

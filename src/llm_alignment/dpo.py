"""Direct preference optimization with a frozen SFT reference policy."""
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
from torch.nn import functional as F

from .baseline import instruction_eval, load_model
from .data import Example, instruction_batch, instruction_splits
from .lora import fingerprint
from .preferences import dataset_hash, preference_splits


def preference_batch(pairs, context):
    """Chosen then rejected rows; reuse SFT's response/EOS label mask."""
    examples = [Example(p.instruction, getattr(p, field), p.task)
                for field in ("chosen", "rejected") for p in pairs]
    return instruction_batch(examples, context)


def sequence_logps(logits, labels):
    """Sum response-token log probabilities (including EOS), never prompt/pad."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("invalid logit/label shape")
    mask = labels != -100
    if not mask.any(dim=1).all():
        raise ValueError("each sequence needs a response")
    token_logps = F.log_softmax(logits.float(), dim=-1).gather(
        -1, labels.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    return token_logps.masked_fill(~mask, 0).sum(dim=1)


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta):
    """Negative log sigmoid of beta times reference-relative preference margin."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    shapes = {x.shape for x in (policy_chosen, policy_rejected, reference_chosen, reference_rejected)}
    if len(shapes) != 1 or policy_chosen.numel() == 0:
        raise ValueError("DPO scores must have equal, nonempty shapes")
    margin = (policy_chosen-policy_rejected) - (reference_chosen.detach()-reference_rejected.detach())
    return F.softplus(-beta*margin).mean()


def frozen_reference(source):
    return copy.deepcopy(source).eval().requires_grad_(False)


@torch.no_grad()
def reference_scores(reference, pairs, batch=32):
    """Cache deterministic reference log probabilities once, per ordered split."""
    scores = []
    for start in range(0, len(pairs), batch):
        x,y = preference_batch(pairs[start:start+batch], reference.cfg.context)
        chosen,rejected = sequence_logps(reference(x), y).chunk(2)
        scores.append(torch.stack([chosen,rejected], dim=1))
    return torch.cat(scores)


def teacher_forced_kl(policy_logits, reference_logits, labels):
    """Exact categorical KL(policy || reference) at supplied response contexts."""
    p = F.log_softmax(policy_logits.float(), dim=-1)
    q = F.log_softmax(reference_logits.float(), dim=-1)
    mask = labels != -100
    return ((p.exp()*(p-q)).sum(dim=-1).masked_fill(~mask, 0).sum(), mask.sum())


@torch.no_grad()
def evaluate(policy, reference, pairs, beta, batch=32):
    if not pairs or batch < 1:
        raise ValueError("invalid evaluation batch")
    was_training = policy.training
    policy.eval()
    pc, pr, rc, rr = [], [], [], []
    kl_sum, n_tokens = 0., 0
    for start in range(0, len(pairs), batch):
        x,y = preference_batch(pairs[start:start+batch], policy.cfg.context)
        logits, base = policy(x), reference(x)
        c,r = sequence_logps(logits,y).chunk(2)
        bc,br = sequence_logps(base,y).chunk(2)
        pc.append(c); pr.append(r); rc.append(bc); rr.append(br)
        k,n = teacher_forced_kl(logits,base,y)
        kl_sum += k.item(); n_tokens += n.item()
    pc,pr,rc,rr = map(torch.cat, (pc,pr,rc,rr))
    raw = pc-pr
    margin = raw-(rc-rr)
    if not torch.isfinite(torch.stack([pc,pr,rc,rr])).all() or not math.isfinite(kl_sum):
        raise FloatingPointError("nonfinite evaluation")
    raw_hits = (raw>0).float()+.5*(raw==0).float()
    relative_hits = (margin>0).float()+.5*(margin==0).float()
    groups = {}
    for task in sorted({p.task for p in pairs}):
        idx = [i for i,p in enumerate(pairs) if p.task==task]
        groups[task] = {"pairs": len(idx), "policy_accuracy": raw_hits[idx].mean().item(),
                        "implicit_reward_accuracy": relative_hits[idx].mean().item()}
    result = {"pairs":len(pairs), "dpo_loss":dpo_loss(pc,pr,rc,rr,beta).item(),
              "policy_accuracy":raw_hits.mean().item(),
              "implicit_reward_accuracy":relative_hits.mean().item(),
              "mean_chosen_logp":pc.mean().item(), "mean_rejected_logp":pr.mean().item(),
              "mean_relative_margin":margin.mean().item(),
              "teacher_forced_kl_per_token":max(0.,kl_sum/n_tokens),
              "kl_tokens":n_tokens, "by_task":groups}
    policy.train(was_training)
    return result


def run(source, *, steps=200, batch=16, lr=.0003, beta=.1, seed=7, eval_every=20,
        threads=1, checkpoint=None):
    if min(steps,batch,eval_every,threads)<1 or not math.isfinite(lr) or lr<=0 or not math.isfinite(beta) or beta<=0:
        raise ValueError("invalid training configuration")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    splits = preference_splits(seed)
    instructions = instruction_splits(seed)
    source_hash = fingerprint(source)
    reference = frozen_reference(source)
    policy = copy.deepcopy(source).requires_grad_(True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    train = splits["train"]
    started = time.perf_counter()
    cache = reference_scores(reference, train)
    cache_seconds = time.perf_counter()-started
    initial = evaluate(policy,reference,splits["validation"],beta)
    best_loss,best_step,best = initial["dpo_loss"],0,copy.deepcopy(policy.state_dict())
    curve,losses,elapsed = [{"step":0,**initial}],[],0.
    for step in range(1,steps+1):
        started = time.perf_counter()
        idx = rng.choices(range(len(train)),k=batch)
        x,y = preference_batch([train[i] for i in idx],policy.cfg.context)
        ref = cache[idx]
        optimizer.zero_grad(set_to_none=True)
        chosen,rejected = sequence_logps(policy(x),y).chunk(2)
        loss = dpo_loss(chosen,rejected,ref[:,0],ref[:,1],beta)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite DPO loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        elapsed += time.perf_counter()-started
        if step%eval_every==0 or step==steps:
            val = evaluate(policy,reference,splits["validation"],beta)
            curve.append({"step":step,**val})
            if val["dpo_loss"]<best_loss:
                best_loss,best_step,best = val["dpo_loss"],step,copy.deepcopy(policy.state_dict())
    policy.load_state_dict(best)
    policy.eval()
    if fingerprint(source)!=source_hash or fingerprint(reference)!=source_hash or any(p.grad is not None for p in reference.parameters()):
        raise AssertionError("source or frozen reference changed")
    reload_exact = None
    if checkpoint:
        path = Path(checkpoint)
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"format_version":1,"model_config":asdict(policy.cfg),
                    "model_state":policy.state_dict(),"source_sha256":source_hash,
                    "data_seed":seed,"selection_step":best_step,"beta":beta},path)
        restored = load_model(path).eval()
        x,_ = preference_batch(splits["validation"][:4],policy.cfg.context)
        with torch.no_grad():
            torch.testing.assert_close(restored(x),policy(x),rtol=0,atol=0)
        reload_exact = True
    return {"schema_version":1,"model":asdict(policy.cfg),"source_sha256":source_hash,
            "parameters":sum(p.numel() for p in policy.parameters()),
            "environment":{"python":platform.python_version(),"torch":str(torch.__version__)},
            "workload":{"steps":steps,"batch":batch,"lr":lr,"beta":beta,"seed":seed,"threads":threads,
                        "eval_every":eval_every,"split_sizes":{k:len(v) for k,v in splits.items()},
                        "split_sha256":{k:dataset_hash(v) for k,v in splits.items()}},
            "selection":{"best_step":best_step,"validation_dpo_loss":best_loss},
            "sft_test":evaluate(reference,reference,splits["test"],beta),
            "dpo_test":evaluate(policy,reference,splits["test"],beta),
            "sft_instructions":instruction_eval(reference,instructions["test"]),
            "dpo_instructions":instruction_eval(policy,instructions["test"]),
            "validation_curve":curve,"training_loss":losses,"reference_cache_seconds":cache_seconds,
            "reference_cache_bytes":cache.numel()*cache.element_size(),
            "training_seconds":elapsed,"pairs_per_second":steps*batch/elapsed,
            "checks":{"source_unchanged":True,"reference_unchanged":True,"checkpoint_reload_exact":reload_exact}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft",type=Path,required=True)
    for name,default in (("steps",200),("batch",16),("seed",7),("eval-every",20),("threads",1)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--beta",type=float,default=.1)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    report=run(load_model(a.sft),steps=a.steps,batch=a.batch,lr=a.lr,beta=a.beta,seed=a.seed,
               eval_every=a.eval_every,threads=a.threads,checkpoint=a.checkpoint)
    rendered=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(rendered)
    print(rendered,end="")


if __name__=="__main__":
    main()

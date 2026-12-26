"""Critic-free GRPO with within-prompt reward normalization and clipped updates."""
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

from .baseline import load_model, instruction_eval
from .data import instruction_splits
from .lora import fingerprint
from .reward import load_reward
from .rl_metrics import rl_payload
from .rollout import action_logps, generate_batch, pack, terminal_rewards, task_eval


def group_advantages(rewards, group_size):
    """Normalize rewards within each contiguous group, using population std.

    Identical rewards have zero advantage; no cross-prompt baseline is used.
    """
    if rewards.ndim!=1 or group_size<2 or not rewards.numel() or rewards.numel()%group_size:
        raise ValueError("nonempty complete reward groups of size >=2 required")
    if not torch.isfinite(rewards).all():
        raise ValueError("nonfinite rewards")
    grouped=rewards.detach().reshape(-1,group_size)
    centered=grouped-grouped.mean(1,keepdim=True)
    std=grouped.std(1,unbiased=False,keepdim=True)
    return torch.where(std>0,centered/(std+1e-8),0.).flatten()


def completion_mean(values, mask):
    if values.shape!=mask.shape or values.ndim!=2 or not mask.any(1).all():
        raise ValueError("each completion needs at least one valid action")
    return (values.masked_fill(~mask,0.).sum(1)/mask.sum(1)).mean()


def grpo_terms(new, old, ref, advantage, mask, epsilon):
    """Per-completion mean of clipped surrogate and sampled reference KL.

    Mask positions before exponentiation; cached old/ref scores are detached.
    """
    if not 0<epsilon<1 or new.shape!=old.shape or new.shape!=ref.shape or new.shape!=mask.shape:
        raise ValueError("invalid GRPO inputs")
    if new.ndim!=2 or advantage.shape!=(new.shape[0],):
        raise ValueError("one advantage per completion required")
    delta=(new-old.detach()).masked_fill(~mask,0.)
    ratio=delta.exp()
    a=advantage.detach().unsqueeze(1)
    surrogate=torch.minimum(ratio*a,ratio.clamp(1-epsilon,1+epsilon)*a)
    log_ref_ratio=(ref.detach()-new).masked_fill(~mask,0.)
    kl=log_ref_ratio.expm1()-log_ref_ratio
    return -completion_mean(surrogate,mask),completion_mean(kl,mask),ratio


@torch.no_grad()
def collect(policy, reference, prompts, group_size, generator, max_new, reward_model=None):
    if group_size<2 or not prompts:
        raise ValueError("nonempty prompts and group_size >=2 required")
    examples=[e for e in prompts for _ in range(group_size)]
    trajectories=generate_batch(policy,examples,max_new,generator)
    x,y,mask=pack(trajectories)
    old=action_logps(policy(x)).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    ref=action_logps(reference(x)).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    rewards,scores=terminal_rewards(trajectories,examples,reward_model)
    adv=group_advantages(rewards,group_size)
    std=rewards.reshape(-1,group_size).std(1,unbiased=False)
    return (x,y,mask,old,ref,adv), {
        "mean_terminal_reward":rewards.mean().item(),
        "mean_oracle_reward":sum(s[0] for s in scores)/len(scores),
        "strict_exact_match":sum(s[1] for s in scores)/len(scores),
        "zero_variance_group_fraction":(std==0).float().mean().item(),
        "mean_group_reward_std":std.mean().item(),
        "sampled_log_ratio_per_token":(old-ref)[mask].mean().item(),
        "actions":int(mask.sum()),"mean_length":mask.sum().item()/len(examples)}


def update(policy, optimizer, rollout, epsilon, kl_beta, entropy_coef, epochs):
    x,y,mask,old,ref,adv=rollout
    for _ in range(epochs):
        lp=action_logps(policy(x))
        new=lp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        p_loss,kl,_=grpo_terms(new,old,ref,adv,mask,epsilon)
        entropy=completion_mean(-(lp.exp()*lp).sum(-1),mask)
        loss=p_loss+kl_beta*kl-entropy_coef*entropy
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite GRPO objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        lp=action_logps(policy(x))
        new=lp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        p_loss,kl,ratio=grpo_terms(new,old,ref,adv,mask,epsilon)
        delta=(new-old).masked_fill(~mask,0.)
        result={"policy_loss":p_loss.item(),"reference_kl_estimator":kl.item(),
                "entropy":completion_mean(-(lp.exp()*lp).sum(-1),mask).item(),
                "approx_update_kl":completion_mean(delta.expm1()-delta,mask).item(),
                "clip_fraction":completion_mean(((ratio-1).abs()>epsilon).float(),mask).item()}
        if not all(math.isfinite(v) for v in result.values()):
            raise FloatingPointError("nonfinite GRPO diagnostics")
    return result


def run(source, *, iterations=60,groups=4,group_size=4,epochs=2,max_new=8,lr=.0003,
        kl_beta=.05,epsilon=.2,entropy_coef=.01,seed=7,eval_every=10,threads=1,
        checkpoint=None,reward_model=None):
    if min(iterations,groups,epochs,max_new,eval_every,threads)<1 or group_size<2:
        raise ValueError("positive training sizes and group_size >=2 required")
    if not all(math.isfinite(v) for v in (lr,kl_beta,epsilon,entropy_coef)) or not (
        lr>0 and kl_beta>=0 and 0<epsilon<1 and entropy_coef>=0):
        raise ValueError("invalid GRPO coefficients")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng=random.Random(seed)
    generator=torch.Generator().manual_seed(seed+100)
    source_hash=fingerprint(source)
    policy=copy.deepcopy(source).requires_grad_(True)
    reference=copy.deepcopy(source).eval().requires_grad_(False)
    reward_hash=fingerprint(reward_model) if reward_model is not None else None
    if reward_model is not None:
        reward_model=copy.deepcopy(reward_model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(policy.parameters(),lr=lr)
    data=instruction_splits(seed)
    val=task_eval(policy,data["validation"],max_new)
    best_score,best_step,best=val["mean_oracle_reward"],0,copy.deepcopy(policy.state_dict())
    curve,history,elapsed=[{"iteration":0,**val}],[],0.
    for step in range(1,iterations+1):
        prompts=rng.choices(data["train"],k=groups)
        started=time.perf_counter()
        rollout,metrics=collect(policy,reference,prompts,group_size,generator,max_new,reward_model)
        metrics.update(update(policy,optimizer,rollout,epsilon,kl_beta,entropy_coef,epochs))
        elapsed+=time.perf_counter()-started
        history.append({"iteration":step,**metrics})
        if step%eval_every==0 or step==iterations:
            val=task_eval(policy,data["validation"],max_new)
            curve.append({"iteration":step,**val})
            if val["mean_oracle_reward"]>best_score:
                best_score,best_step,best=val["mean_oracle_reward"],step,copy.deepcopy(policy.state_dict())
    memory=rl_payload(policy,optimizer,reference,rollout,reward_model)
    final_policy_changed=fingerprint(policy)!=source_hash
    policy.load_state_dict(best)
    selected_policy_changed=fingerprint(policy)!=source_hash
    if fingerprint(source)!=source_hash or fingerprint(reference)!=source_hash or any(p.grad is not None for p in reference.parameters()):
        raise AssertionError("source/reference mutated")
    if reward_model is not None and fingerprint(reward_model)!=reward_hash:
        raise AssertionError("reward model mutated")
    reloaded=None
    if checkpoint:
        path=Path(checkpoint); path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"format_version":1,"model_config":asdict(source.cfg),"model_state":policy.state_dict(),
                    "source_sha256":source_hash,"selection_iteration":best_step,"data_seed":seed},path)
        fresh=load_model(path)
        x,_,_=pack(generate_batch(policy,data["validation"][:4],max_new,greedy=True))
        with torch.no_grad():
            torch.testing.assert_close(fresh(x),policy(x),rtol=0,atol=0)
        reloaded=True
    def test(model):
        return {"greedy":task_eval(model,data["test"],max_new),
                "sampled":task_eval(model,data["test"],max_new,generator=torch.Generator().manual_seed(seed+200),greedy=False),
                "instruction":instruction_eval(model,data["test"])}
    return {"schema_version":1,"model":asdict(source.cfg),"source_sha256":source_hash,
            "reward_mode":"learned" if reward_model is not None else "oracle_edit_similarity",
            "reward_sha256":reward_hash,
            "environment":{"python":platform.python_version(),"torch":str(torch.__version__)},
            "workload":{"iterations":iterations,"groups":groups,"group_size":group_size,"batch":groups*group_size,
                        "epochs":epochs,"max_new":max_new,"lr":lr,"kl_beta":kl_beta,"epsilon":epsilon,
                        "entropy_coef":entropy_coef,"seed":seed,"eval_every":eval_every,"threads":threads,
                        "split_sizes":{k:len(v) for k,v in data.items()}},
            "selection":{"best_iteration":best_step,"validation_oracle_reward":best_score},
            "sft_test":test(reference),"grpo_test":test(policy),
            "validation_curve":curve,"training_history":history,"training_seconds":elapsed,
            "rollouts_per_second":iterations*groups*group_size/elapsed,
            "trainable_parameters":sum(p.numel() for p in policy.parameters()),"tensor_payload":memory,
            "checks":{"source_unchanged":True,"reference_unchanged":True,
                      "reward_unchanged":True if reward_model is not None else None,"checkpoint_reload_exact":reloaded,
                      "final_policy_changed":final_policy_changed,"selected_policy_changed":selected_policy_changed}}


def compare(ppo,grpo):
    """Require equal rollout budgets and common settings, not identical prompts."""
    keys=("iterations","batch","epochs","max_new","lr","kl_beta","epsilon","entropy_coef",
          "seed","eval_every","threads","split_sizes")
    if any(ppo[k]!=grpo[k] for k in ("source_sha256","reward_mode","reward_sha256","model","environment")) or any(
        ppo["workload"][k]!=grpo["workload"][k] for k in keys):
        raise ValueError("mismatched PPO and GRPO reference runs")
    def summarize(report,name):
        return {"selection":report["selection"],"test":report[name+"_test"],
                "trainable_parameters":report["trainable_parameters"],"tensor_payload":report["tensor_payload"],
                "rollouts_per_second":report["rollouts_per_second"],"training_seconds":report["training_seconds"]}
    return {"schema_version":1,"source_sha256":ppo["source_sha256"],"environment":ppo["environment"],
            "matched_workload":{k:ppo["workload"][k] for k in keys},
            "grpo_group_size":grpo["workload"]["group_size"],
            "ppo":summarize(ppo,"ppo"),"grpo":summarize(grpo,"grpo"),
            "limitations":"Same rollout budget, not matched prompt draws; different KL formulation and weighting. Tensor payload excludes activation memory and peak RSS."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft",type=Path,required=True)
    p.add_argument("--reward-checkpoint",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--ppo-report",type=Path)
    p.add_argument("--comparison-output",type=Path)
    for name,default in (("iterations",60),("groups",4),("group-size",4),("epochs",2),("max-new",8),
                         ("seed",7),("eval-every",10),("threads",1)):
        p.add_argument("--"+name,type=int,default=default)
    for name,default in (("lr",.0003),("kl-beta",.05),("epsilon",.2),("entropy-coef",.01)):
        p.add_argument("--"+name,type=float,default=default)
    a=p.parse_args()
    if bool(a.ppo_report)!=bool(a.comparison_output):
        p.error("--ppo-report and --comparison-output must be supplied together")
    report=run(load_model(a.sft),iterations=a.iterations,groups=a.groups,group_size=a.group_size,
               epochs=a.epochs,max_new=a.max_new,lr=a.lr,kl_beta=a.kl_beta,epsilon=a.epsilon,
               entropy_coef=a.entropy_coef,seed=a.seed,eval_every=a.eval_every,threads=a.threads,
               checkpoint=a.checkpoint,reward_model=load_reward(a.reward_checkpoint) if a.reward_checkpoint else None)
    rendered=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(rendered)
    if a.ppo_report:
        comparison=compare(json.loads(a.ppo_report.read_text()),report)
        a.comparison_output.parent.mkdir(parents=True,exist_ok=True)
        a.comparison_output.write_text(json.dumps(comparison,indent=2,allow_nan=False)+"\n")
    print(rendered,end="")


if __name__=="__main__":
    main()

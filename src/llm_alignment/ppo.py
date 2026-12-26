"""Token-level PPO with a shared actor-critic backbone and frozen SFT reference."""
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

from .baseline import load_model, instruction_eval
from .data import instruction_splits
from .lora import fingerprint
from .reward import load_reward
from .rl_metrics import rl_payload
from .rollout import action_logps, generate_batch, pack, terminal_rewards, task_eval


class ActorCritic(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.policy=copy.deepcopy(source).requires_grad_(True)
        self.value=nn.Linear(source.cfg.width,1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self,tokens):
        h=self.policy.hidden(tokens)
        return self.policy.output(h),self.value(h).squeeze(-1)


def gae(rewards, values, mask, gamma=1., lam=.95):
    """Finite episode GAE: EOS and generation cap terminate, no bootstrap."""
    if rewards.shape!=values.shape or mask.shape!=values.shape or values.ndim!=2:
        raise ValueError("invalid GAE shapes")
    if not 0<=gamma<=1 or not 0<=lam<=1:
        raise ValueError("gamma/lambda must be in [0,1]")
    adv=torch.zeros_like(values)
    carry=torch.zeros_like(values[:,0])
    next_value=torch.zeros_like(carry)
    for i in reversed(range(values.shape[1])):
        delta=rewards[:,i]+gamma*next_value-values[:,i]
        carry=torch.where(mask[:,i],delta+gamma*lam*carry,0.)
        adv[:,i]=carry
        next_value=torch.where(mask[:,i],values[:,i],0.)
    return adv, (adv+values).masked_fill(~mask,0.)


def clipped_policy_loss(new_logp,old_logp,advantage,epsilon):
    if new_logp.shape!=old_logp.shape or new_logp.shape!=advantage.shape or not new_logp.numel():
        raise ValueError("invalid PPO vectors")
    if not 0<epsilon<1:
        raise ValueError("clip epsilon must be in (0,1)")
    ratio=(new_logp-old_logp.detach()).exp()
    advantage=advantage.detach()
    return -torch.minimum(ratio*advantage,ratio.clamp(1-epsilon,1+epsilon)*advantage).mean()


@torch.no_grad()
def collect(actor, reference, examples, generator, max_new, kl_beta, gamma, lam, reward_model=None):
    trajectories=generate_batch(actor.policy,examples,max_new,generator)
    x,y,mask=pack(trajectories)
    logits,values=actor(x)
    old=action_logps(logits).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    ref=action_logps(reference(x)).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    sampled_kl=(old-ref).masked_fill(~mask,0.)
    rewards=-kl_beta*sampled_kl
    terminal,scores=terminal_rewards(trajectories,examples,reward_model)
    final=mask.shape[1]-1-mask.flip(1).long().argmax(1)
    rewards[torch.arange(len(examples)),final]+=terminal
    adv,returns=gae(rewards,values,mask,gamma,lam)
    valid=adv[mask]
    adv=(adv-valid.mean())/(valid.std(unbiased=False)+1e-8)
    adv=adv.masked_fill(~mask,0.)
    return (x,y,mask,old,adv,returns), {
        "mean_terminal_reward":terminal.mean().item(),
        "mean_oracle_reward":sum(s[0] for s in scores)/len(scores),
        "strict_exact_match":sum(s[1] for s in scores)/len(scores),
        "sampled_kl_per_token":sampled_kl[mask].mean().item(),
        "actions":int(mask.sum()), "mean_length":mask.sum().item()/len(examples)}


def update(actor, optimizer, rollout, epsilon, value_coef, entropy_coef, epochs):
    x,y,mask,old,adv,returns=rollout
    for _ in range(epochs):
        logits,values=actor(x)
        lp=action_logps(logits)
        new=lp.gather(-1,y.unsqueeze(-1)).squeeze(-1)[mask]
        actor_loss=clipped_policy_loss(new,old[mask],adv[mask],epsilon)
        value_loss=(values[mask]-returns[mask]).square().mean()
        entropy=-(lp[mask].exp()*lp[mask]).sum(-1).mean()
        loss=actor_loss+value_coef*value_loss-entropy_coef*entropy
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite PPO loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        logits,values=actor(x)
        lp=action_logps(logits)
        delta=lp.gather(-1,y.unsqueeze(-1)).squeeze(-1)[mask]-old[mask]
        ratio=delta.exp()
        diagnostics={"policy_loss":clipped_policy_loss(delta,torch.zeros_like(delta),adv[mask],epsilon).item(),
                     "value_loss":(values[mask]-returns[mask]).square().mean().item(),
                     "entropy":-(lp[mask].exp()*lp[mask]).sum(-1).mean().item(),
                     "approx_update_kl":(ratio-1-delta).mean().item(),
                     "clip_fraction":((ratio-1).abs()>epsilon).float().mean().item()}
        if not all(math.isfinite(v) for v in diagnostics.values()):
            raise FloatingPointError("nonfinite PPO diagnostics")
    return diagnostics


def run(source, *, iterations=60,batch=16,epochs=2,max_new=8,lr=.0003,kl_beta=.05,
        epsilon=.2,gamma=1.,lam=.95,value_coef=.5,entropy_coef=.01,seed=7,eval_every=10,
        threads=1,checkpoint=None,reward_model=None):
    if min(iterations,batch,epochs,max_new,eval_every,threads)<1:
        raise ValueError("positive training sizes required")
    if not all(math.isfinite(v) for v in (lr,kl_beta,epsilon,gamma,lam,value_coef,entropy_coef)) or not (
        lr>0 and kl_beta>=0 and 0<epsilon<1 and 0<=gamma<=1 and 0<=lam<=1 and value_coef>=0 and entropy_coef>=0):
        raise ValueError("invalid PPO coefficients")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng=random.Random(seed)
    generator=torch.Generator().manual_seed(seed+100)
    source_hash=fingerprint(source)
    actor=ActorCritic(source)
    reference=copy.deepcopy(source).eval().requires_grad_(False)
    reward_hash=fingerprint(reward_model) if reward_model is not None else None
    if reward_model is not None:
        reward_model=copy.deepcopy(reward_model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(actor.parameters(),lr=lr)
    data=instruction_splits(seed)
    val=task_eval(actor.policy,data["validation"],max_new)
    best_score,best_step,best=val["mean_oracle_reward"],0,copy.deepcopy(actor.state_dict())
    curve,history,elapsed=[{"iteration":0,**val}],[],0.
    for step in range(1,iterations+1):
        examples=rng.choices(data["train"],k=batch)
        started=time.perf_counter()
        rollout,metrics=collect(actor,reference,examples,generator,max_new,kl_beta,gamma,lam,reward_model)
        metrics.update(update(actor,optimizer,rollout,epsilon,value_coef,entropy_coef,epochs))
        elapsed+=time.perf_counter()-started
        history.append({"iteration":step,**metrics})
        if step%eval_every==0 or step==iterations:
            val=task_eval(actor.policy,data["validation"],max_new)
            curve.append({"iteration":step,**val})
            if val["mean_oracle_reward"]>best_score:
                best_score,best_step,best=val["mean_oracle_reward"],step,copy.deepcopy(actor.state_dict())
    memory=rl_payload(actor,optimizer,reference,rollout,reward_model)
    final_policy_changed=fingerprint(actor.policy)!=source_hash
    actor.load_state_dict(best)
    selected_policy_changed=fingerprint(actor.policy)!=source_hash
    if fingerprint(source)!=source_hash or fingerprint(reference)!=source_hash or any(p.grad is not None for p in reference.parameters()):
        raise AssertionError("source/reference mutated")
    if reward_model is not None and fingerprint(reward_model)!=reward_hash:
        raise AssertionError("reward model mutated")
    reloaded=None
    if checkpoint:
        path=Path(checkpoint)
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"format_version":1,"model_config":asdict(source.cfg),
                    "model_state":actor.policy.state_dict(),"source_sha256":source_hash,
                    "selection_iteration":best_step,"data_seed":seed},path)
        fresh=load_model(path)
        x,_,_=pack(generate_batch(actor.policy,data["validation"][:4],max_new,greedy=True))
        with torch.no_grad():
            torch.testing.assert_close(fresh(x),actor.policy(x),rtol=0,atol=0)
        reloaded=True
    # Evaluate both policies only after selection; greedy and fixed sampled seeds.
    def test(policy):
        return {"greedy":task_eval(policy,data["test"],max_new),
                "sampled":task_eval(policy,data["test"],max_new,
                    generator=torch.Generator().manual_seed(seed+200),greedy=False),
                "instruction":instruction_eval(policy,data["test"])}
    return {"schema_version":1,"model":asdict(source.cfg),"source_sha256":source_hash,
            "reward_mode":"learned" if reward_model is not None else "oracle_edit_similarity",
            "reward_sha256":reward_hash,
            "environment":{"python":platform.python_version(),"torch":str(torch.__version__)},
            "workload":{"iterations":iterations,"batch":batch,"epochs":epochs,"max_new":max_new,
                        "lr":lr,"kl_beta":kl_beta,"epsilon":epsilon,"gamma":gamma,"lambda":lam,
                        "value_coef":value_coef,"entropy_coef":entropy_coef,"seed":seed,
                        "eval_every":eval_every,"threads":threads,
                        "split_sizes":{k:len(v) for k,v in data.items()}},
            "selection":{"best_iteration":best_step,"validation_oracle_reward":best_score},
            "sft_test":test(reference),"ppo_test":test(actor.policy),
            "validation_curve":curve,"training_history":history,"training_seconds":elapsed,
            "tensor_payload":memory,"trainable_parameters":sum(p.numel() for p in actor.parameters()),
            "rollouts_per_second":iterations*batch/elapsed,
            "checks":{"source_unchanged":True,"reference_unchanged":True,
                      "reward_unchanged":True if reward_model is not None else None,"checkpoint_reload_exact":reloaded,
                      "final_policy_changed":final_policy_changed,"selected_policy_changed":selected_policy_changed}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft",type=Path,required=True)
    p.add_argument("--reward-checkpoint",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path)
    for name,default in (("iterations",60),("batch",16),("epochs",2),("max-new",8),("seed",7),
                         ("eval-every",10),("threads",1)):
        p.add_argument("--"+name,type=int,default=default)
    for name,default in (("lr",.0003),("kl-beta",.05),("epsilon",.2),("gamma",1.),
                         ("lam",.95),("value-coef",.5),("entropy-coef",.01)):
        p.add_argument("--"+name,type=float,default=default)
    a=p.parse_args()
    report=run(load_model(a.sft),iterations=a.iterations,batch=a.batch,epochs=a.epochs,max_new=a.max_new,
               lr=a.lr,kl_beta=a.kl_beta,epsilon=a.epsilon,gamma=a.gamma,lam=a.lam,value_coef=a.value_coef,
               entropy_coef=a.entropy_coef,seed=a.seed,eval_every=a.eval_every,threads=a.threads,
               checkpoint=a.checkpoint,reward_model=load_reward(a.reward_checkpoint) if a.reward_checkpoint else None)
    rendered=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(rendered)
    print(rendered,end="")


if __name__=="__main__":
    main()

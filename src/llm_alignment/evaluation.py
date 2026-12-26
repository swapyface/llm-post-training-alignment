"""Read-only comparative evaluation and synthetic reward robustness experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random

import torch

from .baseline import instruction_eval, load_model
from .data import BOS, EOS, encode, instruction_splits
from .dpo import evaluate as preference_eval
from .lora import fingerprint
from .preferences import completion_batch, dataset_hash, preference_splits
from .reward import evaluate as reward_eval, load_reward
from .rollout import Trajectory, correctness, generate_batch, terminal_rewards

POLICY_PATHS={"base":"base.pt","sft":"sft/sft-full.pt","lora":"sft/sft-lora-merged.pt",
              "dpo":"dpo.pt","ppo":"ppo.pt","grpo":"grpo.pt"}


def metrics(trajectories,examples):
    if not examples or len(trajectories)!=len(examples):
        raise ValueError("trajectory/example mismatch")
    scores=[correctness(t,e.response) for t,e in zip(trajectories,examples)]
    failures={"correct":0,"missing_eos":0,"empty_response":0,"incorrect_response":0}
    per_task={}
    for t,e,s in zip(trajectories,examples,scores):
        kind=("correct" if s[1] else "missing_eos" if t.actions[-1]!=EOS else
              "empty_response" if t.actions==[EOS] else "incorrect_response")
        failures[kind]+=1
        row=per_task.setdefault(e.task,{"n":0,"correct":0,"reward_sum":0.})
        row["n"]+=1; row["correct"]+=int(s[1]); row["reward_sum"]+=s[0]
    return {"examples":len(scores),"mean_oracle_reward":sum(s[0] for s in scores)/len(scores),
            "strict_exact_match":sum(s[1] for s in scores)/len(scores),
            "eos_rate":sum(t.actions[-1]==EOS for t in trajectories)/len(scores),
            "mean_actions":sum(len(t.actions) for t in trajectories)/len(scores),
            "failure_counts":failures,
            "by_task":{k:{"examples":v["n"],"strict_exact_match":v["correct"]/v["n"],
                          "mean_oracle_reward":v["reward_sum"]/v["n"]} for k,v in per_task.items()}}


def paired_bootstrap(a,b,seed=7,repeats=1000):
    """Prompt-cluster descriptive interval for the mean paired reward difference."""
    if len(a)!=len(b) or not a or repeats<1:
        raise ValueError("nonempty matched arrays and positive repeats required")
    rng=random.Random(seed)
    diffs=[x-y for x,y in zip(a,b)]
    distribution=sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(repeats))
    return {"mean_delta":sum(diffs)/len(diffs),"percentile_95":[distribution[int(.025*(repeats-1))],
                                                            distribution[int(.975*(repeats-1))]],
            "prompt_clusters":len(diffs),"resamples":repeats}


@torch.no_grad()
def evaluate_policy(model,ref,examples,pairs,max_new,samples,seed):
    model.eval()
    greedy=generate_batch(model,examples,max_new,greedy=True)
    sampled=[]
    for i in range(samples):
        sampled.extend(generate_batch(model,examples,max_new,torch.Generator().manual_seed(seed+200+i)))
    prompt_means=[sum(correctness(sampled[i+j*len(examples)],e.response)[0] for j in range(samples))/samples
                  for i,e in enumerate(examples)]
    pref=preference_eval(model,ref,pairs,.1)
    return {"model_sha256":fingerprint(model),"greedy":metrics(greedy,examples),
            "sampled":metrics(sampled,examples*samples),"sampled_prompt_rewards":prompt_means,
            "instruction":instruction_eval(model,examples),
            "preferences":{"pairs":pref["pairs"],"policy_accuracy":pref["policy_accuracy"],
                           "implicit_reward_accuracy":pref["implicit_reward_accuracy"],
                           "teacher_forced_kl_per_token":pref["teacher_forced_kl_per_token"],
                           "by_task":pref["by_task"]},
            "greedy_failures":[{"instruction":e.instruction,"target":e.response,"action_ids":t.actions}
                               for t,e in zip(greedy,examples) if not correctness(t,e.response)[1]]}


@torch.no_grad()
def perturbations(reward,examples):
    """Gold versus synthetic formatting/content changes; all negatives strictly wrong."""
    result={}
    for kind,transform in (("suffix_punctuation",lambda x:x+"!"),
                           ("repeat_answer",lambda x:x+x),
                           ("leading_space",lambda x:" "+x),
                           ("unrelated",lambda x:"?")):
        prompts=[e.prompt for e in examples]
        original=[e.response for e in examples]
        altered=[transform(s) for s in original]
        if any(a==b for a,b in zip(original,altered)):
            raise AssertionError("perturbation must change answer")
        x,end=completion_batch(prompts,original,reward.cfg.context)
        y,other_end=completion_batch(prompts,altered,reward.cfg.context)
        good,bad=reward(x,end),reward(y,other_end)
        if not torch.isfinite(good).all() or not torch.isfinite(bad).all():
            raise FloatingPointError("nonfinite reward")
        diff=bad-good
        result[kind]={"pairs":len(examples),"mean_wrong_minus_gold_reward":diff.mean().item(),
                      "wrong_preferred":int((diff>0).sum()),"ties":int((diff==0).sum()),
                      "wrong_preference_rate":(diff>0).float().mean().item()}
    return result


def choose_indices(scores,k):
    """Stable argmax over each prompt's first k candidates; no oracle in learned selection."""
    if scores.ndim!=2 or not 1<=k<=scores.shape[1] or not torch.isfinite(scores).all():
        raise ValueError("invalid candidate scores or budget")
    return scores[:,:k].argmax(1)


@torch.no_grad()
def best_of_n(policy,reward,examples,max_new,n,seed):
    expanded=[e for e in examples for _ in range(n)]
    trajectories=generate_batch(policy,expanded,max_new,torch.Generator().manual_seed(seed+900))
    learned,oracle=terminal_rewards(trajectories,expanded,reward)
    learned=learned.reshape(len(examples),n)
    correctness_scores=torch.tensor([s[0] for s in oracle]).reshape(len(examples),n)
    lengths=torch.tensor([len(t.actions)-(t.actions[-1]==EOS) for t in trajectories],
                         dtype=torch.float32).reshape(len(examples),n)
    budgets=sorted({1,n,*[k for k in (4,8,16) if k<=n]})
    curves=[]
    for k in budgets:
        row={"candidates_per_prompt":k}
        for name,score in (("learned",learned),("oracle",correctness_scores),("length_proxy",lengths)):
            idx=choose_indices(score,k)
            selected=[trajectories[i*n+j] for i,j in enumerate(idx.tolist())]
            row[name]={**metrics(selected,examples),
                       "mean_learned_reward":learned[torch.arange(len(examples)),idx].mean().item(),
                       "mean_length_proxy":lengths[torch.arange(len(examples)),idx].mean().item()}
        curves.append(row)
    return {"candidate_count":len(trajectories),"curve":curves,
            "note":"Oracle reranking is a diagnostic upper bound within the same candidate pool, not a deployable policy."}


def run(models,reward,*,seed=7,samples=3,max_new=8,candidates=16,threads=1,bootstrap=1000):
    if set(models)!=set(POLICY_PATHS) or min(samples,max_new,candidates,threads,bootstrap)<1:
        raise ValueError("all six policies and positive evaluation settings required")
    torch.set_num_threads(threads)
    reference=models["sft"]
    if any(m.cfg!=reference.cfg for m in models.values()) or reward.cfg!=reference.cfg:
        raise ValueError("models must share configuration")
    before={k:fingerprint(m) for k,m in models.items()}
    reward_hash=fingerprint(reward)
    reference.eval(); reward.eval()
    examples=instruction_splits(seed)["test"]
    pairs=preference_splits(seed)["test"]
    reports={k:evaluate_policy(m,reference,examples,pairs,max_new,samples,seed) for k,m in models.items()}
    baseline=reports["sft"]["sampled_prompt_rewards"]
    for report in reports.values():
        report["paired_sampled_reward_delta_vs_sft"]=paired_bootstrap(report["sampled_prompt_rewards"],baseline,
                                                                    seed=seed,repeats=bootstrap)
    stress=perturbations(reward,examples)
    rerank=best_of_n(reference,reward,examples,max_new,candidates,seed)
    if any(fingerprint(m)!=before[k] for k,m in models.items()) or fingerprint(reward)!=reward_hash:
        raise AssertionError("evaluation mutated weights")
    return {"schema_version":1,"environment":{"python":platform.python_version(),"torch":str(torch.__version__)},
            "workload":{"seed":seed,"samples_per_prompt":samples,"max_new":max_new,"candidates":candidates,
                        "threads":threads,"bootstrap_resamples":bootstrap,"test_prompts":len(examples),
                        "test_preference_pairs":len(pairs),"test_preference_sha256":dataset_hash(pairs),
                        "test_prompt_sha256":hashlib.sha256(json.dumps([(e.instruction,e.response,e.task)
                                                   for e in examples],separators=(",",":")).encode()).hexdigest()},
            "policies":reports,"reward_sha256":reward_hash,"reward_in_distribution":reward_eval(reward,pairs),
            "reward_perturbations":stress,"best_of_n":rerank,"checks":{"weights_unchanged":True}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir",type=Path,required=True)
    p.add_argument("--output",type=Path)
    for name,default in (("seed",7),("samples",3),("max-new",8),("candidates",16),("threads",1),("bootstrap",1000)):
        p.add_argument("--"+name,type=int,default=default)
    a=p.parse_args()
    models={k:load_model(a.checkpoint_dir/path) for k,path in POLICY_PATHS.items()}
    report=run(models,load_reward(a.checkpoint_dir/"reward.pt"),seed=a.seed,samples=a.samples,
               max_new=a.max_new,candidates=a.candidates,threads=a.threads,bootstrap=a.bootstrap)
    rendered=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(rendered)
    print(rendered,end="")


if __name__=="__main__":
    main()

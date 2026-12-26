"""CPU profiling: benchmark equivalent serial and batched greedy decoding."""
import argparse
import copy
import json
import math
from pathlib import Path
import platform
import statistics
import time

import torch

from .baseline import load_model,loss
from .data import instruction_batch,instruction_splits
from .lora import fingerprint
from .rollout import generate_batch


def measure(fn,repeats,warmup):
    for _ in range(warmup):
        fn()
    samples=[]
    for _ in range(repeats):
        start=time.perf_counter()
        fn()
        samples.append((time.perf_counter()-start)*1000)
    ordered=sorted(samples)
    return {"median_ms":statistics.median(samples),
            "p95_ms":ordered[math.ceil(.95*len(ordered))-1],"samples_ms":samples}


def profile(model,*,repeats=20,warmup=3,batch=16,max_new=8,threads=1,seed=7):
    if min(repeats,batch,max_new,threads)<1 or warmup<0:
        raise ValueError("invalid profiling settings")
    torch.set_num_threads(threads)
    before=fingerprint(model)
    policy=copy.deepcopy(model).eval()
    examples=instruction_splits(seed)["validation"][:batch]
    if len(examples)!=batch:
        raise ValueError("batch exceeds validation split")
    def serial():
        return [generate_batch(policy,[e],max_new,greedy=True)[0] for e in examples]
    def batched():
        return generate_batch(policy,examples,max_new,greedy=True)
    first,second=serial(),batched()
    if first!=second:
        raise AssertionError("batched decoding did not match serial decoding")
    a=measure(serial,repeats,warmup)
    b=measure(batched,repeats,warmup)
    # Profile one actual forward/backward pass on a separate trainable copy.
    trainable=copy.deepcopy(model).requires_grad_(True).train()
    x,y=instruction_batch(instruction_splits(seed)["train"][:batch],model.cfg.context)
    trainable.zero_grad(set_to_none=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=False,profile_memory=False) as prof:
        loss(trainable(x),y).backward()
    events=sorted(prof.key_averages(),key=lambda e:e.self_cpu_time_total,reverse=True)
    if fingerprint(model)!=before:
        raise AssertionError("profiling mutated source")
    return {"schema_version":1,"environment":{"python":platform.python_version(),"torch":str(torch.__version__),
             "platform":platform.system(),"machine":platform.machine()},
            "source_sha256":before,"parameters":sum(p.numel() for p in model.parameters()),
            "workload":{"batch":batch,"max_new":max_new,"repeats":repeats,"warmup":warmup,
                        "threads":threads,"seed":seed},
            "serial":{**a,"completions_per_second_at_median":batch*1000/a["median_ms"]},
            "batched":{**b,"completions_per_second_at_median":batch*1000/b["median_ms"]},
            "median_speedup":a["median_ms"]/b["median_ms"],
            "generated_actions":sum(len(t.actions) for t in first),
            "training_profile_top_self_cpu":[{"operator":e.key,"self_cpu_us":e.self_cpu_time_total,
                                             "calls":e.count} for e in events[:10]],
            "checks":{"identical_actions":True,"source_unchanged":True}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft",type=Path,required=True)
    p.add_argument("--output",type=Path)
    for name,default in (("repeats",20),("warmup",3),("batch",16),("max-new",8),("threads",1),("seed",7)):
        p.add_argument("--"+name,type=int,default=default)
    a=p.parse_args()
    result=profile(load_model(a.sft),repeats=a.repeats,warmup=a.warmup,batch=a.batch,
                   max_new=a.max_new,threads=a.threads,seed=a.seed)
    rendered=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(rendered)
    print(rendered,end="")


if __name__=="__main__":
    main()

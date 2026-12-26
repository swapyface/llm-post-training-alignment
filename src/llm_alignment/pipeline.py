"""Reproduce every alignment stage in a fresh directory, with artifact hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import torch

from . import __version__,baseline,sft,reward,dpo,ppo,grpo,evaluation,profiling
from .model import ModelConfig


PRESETS={
    "smoke":{"base_steps":20,"sft_steps":20,"preference_steps":20,"rl_iterations":3,
             "base_batch":4,"sft_batch":4,"preference_batch":4,"rl_batch":4,"group_size":2,
             "sft_eval":10,"preference_eval":10,"rl_eval":1,"samples":1,"candidates":2,
             "bootstrap":20,"profile_repeats":3,"profile_warmup":1,"profile_batch":4},
    "reference":{"base_steps":60,"sft_steps":200,"preference_steps":200,"rl_iterations":60,
                 "base_batch":8,"sft_batch":8,"preference_batch":16,"rl_batch":16,"group_size":4,
                 "sft_eval":20,"preference_eval":20,"rl_eval":10,"samples":3,"candidates":16,
                 "bootstrap":1000,"profile_repeats":20,"profile_warmup":3,"profile_batch":16}}


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path,data):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def verify_manifest(root):
    """Verify the recorded output files, refusing absolute or outside paths."""
    root=Path(root).resolve()
    manifest=json.loads((root/"manifest.json").read_text())
    if manifest.get("schema_version")!=1 or manifest.get("status")!="complete" or not manifest.get("artifacts"):
        raise ValueError("invalid or incomplete manifest")
    for item in manifest["artifacts"]:
        relative=Path(item["path"])
        path=(root/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"missing or invalid artifact: {relative}")
        if path.stat().st_size!=item["bytes"] or sha256_file(path)!=item["sha256"]:
            raise ValueError(f"artifact integrity check failed: {relative}")
    return manifest


def run(root,*,preset="smoke",seed=7,threads=1,progress=None):
    if preset not in PRESETS or threads<1:
        raise ValueError("invalid preset or thread count")
    root=Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("output directory must be empty; refusing to overwrite an existing run")
    root.mkdir(parents=True,exist_ok=True)
    settings=PRESETS[preset].copy()
    s=settings
    stages=[]
    def execute(name,operation):
        started=time.perf_counter()
        report=operation()
        write_json(root/(name+".json"),report)
        stages.append({"name":name,"wall_seconds":time.perf_counter()-started})
        if progress:
            progress(name)
        return report
    execute("baseline",lambda:baseline.run(ModelConfig(),steps=s["base_steps"],batch=s["base_batch"],
                                           seed=seed,threads=threads,checkpoint=root/"base.pt"))
    base=baseline.load_model(root/"base.pt")
    execute("sft",lambda:sft.compare(base,steps=s["sft_steps"],batch=s["sft_batch"],seed=seed,
                                    eval_every=s["sft_eval"],threads=threads,output_dir=root/"sft"))
    source=baseline.load_model(root/"sft/sft-full.pt")
    pref=dict(steps=s["preference_steps"],batch=s["preference_batch"],seed=seed,
              eval_every=s["preference_eval"],threads=threads)
    execute("reward",lambda:reward.run(source,**pref,checkpoint=root/"reward.pt"))
    execute("dpo",lambda:dpo.run(source,**pref,checkpoint=root/"dpo.pt"))
    rl=dict(iterations=s["rl_iterations"],epochs=2,seed=seed,eval_every=s["rl_eval"],threads=threads)
    pr=execute("ppo",lambda:ppo.run(source,**rl,batch=s["rl_batch"],checkpoint=root/"ppo.pt"))
    gr=execute("grpo",lambda:grpo.run(source,**rl,groups=s["rl_batch"]//s["group_size"],
                                   group_size=s["group_size"],checkpoint=root/"grpo.pt"))
    write_json(root/"rl-comparison.json",grpo.compare(pr,gr))
    models={k:baseline.load_model(root/path) for k,path in evaluation.POLICY_PATHS.items()}
    execute("evaluation",lambda:evaluation.run(models,reward.load_reward(root/"reward.pt"),
                    seed=seed,samples=s["samples"],candidates=s["candidates"],threads=threads,bootstrap=s["bootstrap"]))
    execute("profile",lambda:profiling.profile(source,seed=seed,threads=threads,batch=s["profile_batch"],
                    repeats=s["profile_repeats"],warmup=s["profile_warmup"]))
    artifacts=[{"path":p.relative_to(root).as_posix(),"bytes":p.stat().st_size,"sha256":sha256_file(p)}
               for p in sorted(root.rglob("*")) if p.is_file()]
    manifest={"schema_version":1,"status":"complete","package_version":__version__,
              "environment":{"python":platform.python_version(),"torch":str(torch.__version__)},
              "preset":preset,"seed":seed,"threads":threads,"settings":settings,
              "stages":stages,"artifacts":artifacts}
    write_json(root/"manifest.json",manifest)
    return verify_manifest(root)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--preset",choices=sorted(PRESETS),default="smoke")
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    result=verify_manifest(a.output_dir) if a.verify_only else run(a.output_dir,preset=a.preset,
               seed=a.seed,threads=a.threads,progress=lambda name:print(f"Completed {name}",flush=True))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

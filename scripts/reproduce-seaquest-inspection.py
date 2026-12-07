"""Recompute compact exploratory results without ROMs, checkpoints or Torch."""

import argparse
from collections import Counter
import hashlib
import importlib.util
from io import BytesIO
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=Path("data/seaquest-frequency-inspection"))
    parser.add_argument("--output",type=Path,default=Path("results/seaquest-inspection-reproduction.json"))
    args=parser.parse_args()
    root=args.bundle
    manifest=json.loads((root/"bundle.json").read_text())
    for name,h in manifest["files_sha256"].items():
        if sha_bytes((root/name).read_bytes())!=h:
            raise ValueError("Compact artifact changed: "+name)
    spec=importlib.util.spec_from_file_location("inspection_math","scripts/inspect-seaquest-frequency.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    basic=[json.loads(l) for l in (root/"episodes.jsonl").read_text().splitlines()]
    replay=[json.loads(l) for l in (root/"replay-episodes.jsonl").read_text().splitlines()]
    config=json.loads((root/"provenance.json").read_text())["settings"]
    stored=json.loads((root/"statistics.json").read_text())
    if module.statistics(basic,config)!=stored:
        raise ValueError("Numerical return statistics do not reproduce exactly")
    diagnostics=json.loads((root/"diagnostics.json").read_text())
    validation=json.loads((root/"replay-validation.json").read_text())
    if len(replay)!=900 or len({r["episode_id"] for r in replay})!=900:
        raise ValueError("Replay cohort incomplete")
    pixels=Counter()
    cargo={label:Counter() for label in ("six_underwater","zero_to_three_underwater")}
    total_samples=0
    vertical=np.asarray([a[1] for a in module.ACTIONS])
    horizontal=np.asarray([a[0] for a in module.ACTIONS])
    fire=np.asarray([a[2] for a in module.ACTIONS])
    with ZipFile(root/"sampled-actions.zip") as archive:
        if set(archive.namelist())!={r["telemetry"] for r in replay}:
            raise ValueError("Telemetry archive has the wrong cohort")
        for r in replay:
            content=archive.read(r["telemetry"])
            if sha_bytes(content)!=r["telemetry_sha256"]:
                raise ValueError("Sampled NPZ differs from verified original")
            with np.load(BytesIO(content),allow_pickle=False) as data:
                x=data["rows"]
            if not np.array_equal(x[:,0],np.arange(0,r["verified_decisions"],config["policy_sample_stride"])):
                raise ValueError("Policy sampling clock changed")
            if (x[:,9:12]<0).any() or (x[:,9:12]>=18).any():
                raise ValueError("Invalid greedy action")
            n=len(x);total_samples+=n
            acts=x[:,9:12]
            counts=Counter(sampled_observations=n,
                actor_requested_not_greedy=int((acts[np.arange(n),x[:,1]]!=x[:,8]).sum()))
            active=(x[:,6]==0)&(x[:,3]>46)&(x[:,3]<=141)
            low=active&(x[:,4]>=1)&(x[:,4]<=16)
            normal=active&(x[:,4]>=17)&(x[:,4]<=64)
            for i,j in itertools.combinations(range(3),2):
                for label,mask in (("all",np.ones(n,dtype=bool)),("low",low),("normal",normal),("unclassified",~(low|normal))):
                    prefix=f"seed{i}-seed{j}:{label}:"
                    a,b=acts[mask,i],acts[mask,j]
                    values=dict(samples=len(a),action_disagreement=int((a!=b).sum()),
                        opposed_vertical=int((vertical[a]*vertical[b]<0).sum()),
                        opposed_horizontal=int((horizontal[a]*horizontal[b]<0).sum()),
                        fire_disagreement=int((fire[a]!=fire[b]).sum()))
                    counts.update({prefix+k:v for k,v in values.items()})
            for k,v in counts.items():
                if r["counts"].get(k,0)!=v:
                    raise ValueError("Greedy diagnostic does not reproduce: "+k)
            pixels.update(r["diver_pixels"])
            if r["condition"]=="solo-seed0":
                for label,mask in (("six_underwater",active&(x[:,5]==6)),("zero_to_three_underwater",active&(x[:,5]<=3))):
                    values=vertical[acts[mask]]
                    c=cargo[label]
                    c["samples"]+=len(values);c["episodes"]+=bool(len(values))
                    if len(values):
                        for i in range(3):
                            c[f"seed{i}_up"]+=int((values[:,i]<0).sum())
                            c[f"seed{i}_down"]+=int((values[:,i]>0).sum())
                        for i in (1,2):
                            c[f"seed0_up_seed{i}_down"]+=int(((values[:,0]<0)&(values[:,i]>0)).sum())
    if dict(pixels)!=validation["diver_pixels"]:
        raise ValueError("Pixel validation counts do not reconcile")
    if {k:dict(v) for k,v in cargo.items()}!=diagnostics["seed0_generated_cargo_contexts"]:
        raise ValueError("Cargo-context action counts do not reproduce")
    for name,d in diagnostics["diagnostics"].items():
        selected=[r for r in replay if r["condition"]==name]
        c=Counter()
        for r in selected:c.update(r["counts"])
        for pair,g in d["greedy"].items():
            prefix=pair+":all:"
            if g["samples"]!=c[prefix+"samples"]:
                raise ValueError("Wrong aggregate sample denominator")
            for key in ("action_disagreement","opposed_vertical","opposed_horizontal","fire_disagreement"):
                if g[key]!=c[prefix+key]/g["samples"]:
                    raise ValueError("Aggregate conflict fraction differs")
    result=dict(passed=True,episodes=len(basic),sampled_observations=total_samples,
        return_statistics_exact=True,all_sampled_greedy_counts_exact=True,cargo_contexts_exact=True,
        compact_hashes_verified=True,
        excluded="Numerical reproduction verifies prior pixel counts but does not rerun emulator/pixel validation")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()

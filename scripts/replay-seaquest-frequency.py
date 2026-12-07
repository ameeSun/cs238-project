"""Exact saved-action replay with shared-observation greedy-policy diagnostics."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import itertools
import json
import multiprocessing
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from switching.config import load_checkpoints
from switching.policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from switching.runner import observation_hash
from switching.seaquest_oxygen import pixel_check


def helpers():
    spec=importlib.util.spec_from_file_location("seaquest_trace_helpers","scripts/inspect-seaquest-frequency.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def diver_pixels(frame, raw):
    present=[]
    for i in range(6):
        tile=frame[178:187,58+8*i:66+8*i]
        present.append(bool((tile==[24,26,167]).all(axis=-1).any()))
    if not 0<=raw<=6:
        return "invalid",present
    if raw==6 and not any(present):
        return "six_blink_ambiguous",present
    return ("match" if present==[i<raw for i in range(6)] else "mismatch"),present


def worker(settings, shard_name, destination, pilot):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    h=helpers()
    root=Path(settings["source"])
    output=Path(destination)
    path=root/shard_name/"records.jsonl"
    source_meta=json.loads((root/"run.json").read_text())
    if h.sha(path)!=source_meta["output_sha256"][str(path.relative_to(root))]:
        raise ValueError("Source trace changed")
    original=load_upstream(Path("third_party/atari-agents"))
    entries=load_checkpoints(Path("configs/seaquest-checkpoints.json"))
    policies={a:TorchPolicy(original,entries[a],18) for a in settings["agents"]}
    summaries=[]
    evidence_saved=0
    for rows in h.groups(path,h.conditions(settings)):
        context=rows[0]
        steps=[r for r in rows if r["type"]=="step"]
        env=ALEEnvironment(original,"Seaquest",context["seeds"]["environment"])
        counts=Counter()
        pixel_counts=Counter()
        samples=[]
        try:
            if env.metadata()!=source_meta["environment"]:
                raise ValueError("Replay environment differs from original")
            obs=env.reset()
            done=False
            for d,row in enumerate(steps):
                if done or row["decision"]!=d:
                    raise ValueError("Noncontiguous replay")
                before=row["seaquest"]["before"]
                ram=env.wrapped.ale.getRAM()
                actual=dict(oxygen_raw=int(ram[102]),x=int(ram[70]),y=int(ram[97])+33,
                            crash=int(ram[105]),collected_divers_raw=int(ram[62]))
                if any(before[k]!=v for k,v in actual.items()):
                    raise ValueError("Replayed RAM differs from saved trace")
                if d%settings["policy_sample_stride"]==0:
                    greedy=[policies[a].greedy(obs) for a in settings["agents"]]
                    counts["sampled_observations"]+=1
                    counts["actor_requested_not_greedy"]+=greedy[int(row["controller"][-1])]!=row["action"]
                    for i,j in itertools.combinations(range(3),2):
                        a,b=greedy[i],greedy[j]
                        for group in ("all",before["oxygen_context"]):
                            prefix=f"seed{i}-seed{j}:{group}:"
                            counts[prefix+"samples"]+=1
                            counts[prefix+"action_disagreement"]+=a!=b
                            counts[prefix+"opposed_horizontal"]+=h.ACTIONS[a][0]*h.ACTIONS[b][0]<0
                            counts[prefix+"opposed_vertical"]+=h.ACTIONS[a][1]*h.ACTIONS[b][1]<0
                            counts[prefix+"fire_disagreement"]+=h.ACTIONS[a][2]!=h.ACTIONS[b][2]
                    frame=env.rgb()
                    check=pixel_check(frame,before["oxygen_raw"])
                    counts["oxygen_pixel_checks"]+=1
                    counts["oxygen_pixel_matches"]+=check["matches"]
                    state,slots=diver_pixels(frame,before["collected_divers_raw"])
                    pixel_counts[state]+=1
                    pixel_counts[f"raw{before['collected_divers_raw']}:{state}"]+=1
                    if state in ("mismatch","invalid") and evidence_saved<3:
                        from PIL import Image
                        slug=context["episode_id"].replace(":","_")+f"-d{d}"
                        Image.fromarray(frame).save(output/"evidence"/(slug+".png"))
                        (output/"evidence"/(slug+".json")).write_text(json.dumps(dict(before=before,slots=slots),indent=2)+"\n")
                        evidence_saved+=1
                    samples.append([d,int(row["controller"][-1]),before["x"],before["y"],before["oxygen_raw"],
                        before["collected_divers_raw"],before["crash"],env.status()["lives"],row["action"],*greedy])
                obs,reward,done,_=env.step(row["action"])
                status=env.status()
                if (observation_hash(obs)!=row["observation_sha256"] or reward!=row["reward"] or done!=row["done"]
                        or any(status[k]!=row[k] for k in ("frames","lives","termination_reason"))):
                    raise ValueError("Replay diverged at "+context["episode_id"]+":"+str(d))
            if not done:
                raise ValueError("Replay stopped before episode termination")
            slug=context["episode_id"].replace(":","_")
            target=output/"telemetry"/(slug+".npz")
            np.savez_compressed(target,rows=np.asarray(samples,dtype=np.int32),
                columns=np.asarray(["decision","controller","x","y","oxygen","divers_raw","crash_raw","lives", "requested_action","greedy0","greedy1","greedy2"]))
            summaries.append(dict(episode_id=context["episode_id"],condition=context["condition"],
                seed=context["seeds"]["environment"],verified_decisions=len(steps),counts=dict(counts),
                diver_pixels=dict(pixel_counts),telemetry=str(target.relative_to(output)),telemetry_sha256=h.sha(target)))
        finally:
            env.close()
        if pilot and len(summaries)==9:
            break
    with (output/(Path(shard_name).name+".jsonl")).open("x") as f:
        for r in summaries:
            f.write(json.dumps(r,sort_keys=True)+"\n")
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--settings",type=Path,default=Path("configs/seaquest-frequency-inspection.json"))
    p.add_argument("--output",type=Path,default=Path("results/seaquest-frequency-replay"))
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    h=helpers()
    settings=json.loads(args.settings.read_text())
    if not dependency_report()["compatible"]:
        raise ValueError("Use original-dependency Linux environment")
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"telemetry").mkdir();(args.output/"evidence").mkdir()
    started=time.monotonic()
    meta=dict(status="running",pilot=args.pilot,settings=settings,settings_sha256=h.sha(args.settings),
        implementation_sha256=h.sha(Path(__file__)),trace_helper_sha256=h.sha(Path("scripts/inspect-seaquest-frequency.py")),
        source_run_sha256=h.sha(Path(settings["source"])/"run.json"),dependencies=dependency_report())
    (args.output/"run.json").write_text(json.dumps(meta,indent=2)+"\n")
    results=[]
    try:
        shards=sorted((Path(settings["source"])/"shards").glob("full-*"))
        if args.pilot:
            results=worker(settings,str(shards[0].relative_to(Path(settings["source"]))),str(args.output),True)
        else:
            with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
                pending=[pool.submit(worker,settings,str(path.relative_to(Path(settings["source"]))),str(args.output),False) for path in shards]
                for f in as_completed(pending):
                    results.extend(f.result())
                    print(json.dumps(dict(verified_episodes=len(results))),flush=True)
        if len(results)!=(9 if args.pilot else 900):
            raise ValueError("Unexpected replay cohort size")
        (args.output/"episodes.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in sorted(results,key=lambda r:r["episode_id"])))
        pixels=Counter()
        for r in results:
            pixels.update(r["diver_pixels"])
        meta.update(status="complete",episodes=len(results),verified_decisions=sum(r["verified_decisions"] for r in results),
            elapsed_seconds=time.monotonic()-started,diver_pixels=dict(pixels),
            episodes_sha256=h.sha(args.output/"episodes.jsonl"))
        print(json.dumps({k:meta[k] for k in ("status","episodes","verified_decisions","elapsed_seconds","diver_pixels")}),flush=True)
    except BaseException as error:
        meta.update(status="failed",error=str(error))
        raise
    finally:
        (args.output/"run.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()

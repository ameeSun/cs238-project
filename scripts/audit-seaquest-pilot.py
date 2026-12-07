"""Reconcile Seaquest controls, oxygen diagnostics and full solo episode traces."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def context(f):
    if f["crash"] or not 46 < f["y"] <= 141 or not 1 <= f["oxygen_raw"] <= 64:
        return "unclassified"
    return "low" if f["oxygen_raw"] <= 16 else "normal"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("results/seaquest-pilot"))
    parser.add_argument("--output",type=Path,default=Path("data/seaquest-pilot/trace-audit.json"))
    args=parser.parse_args()
    meta=json.loads((args.source/"run.json").read_text())
    if meta["status"]!="complete":
        raise ValueError("Pilot is incomplete")
    for name,digest in meta["output_sha256"].items():
        if sha(args.source/name)!=digest:
            raise ValueError("Pilot artifact changed: "+name)
    cfg=meta["configuration"]
    episodes={r["episode_id"]:r for r in map(json.loads,(args.source/"episodes.jsonl").read_text().splitlines())}
    expected={(a,cfg["episode_seed_start"]+i) for a in cfg["agents"] for i in range(cfg["episodes_per_policy"])}
    if len(episodes)!=len(expected) or {(r["controller"],r["seeds"]["environment"]) for r in episodes.values()}!=expected:
        raise ValueError("Incomplete or duplicate solo grid")
    seen=set()
    total_steps=checks=matches=0
    max_reward=0
    for path in sorted((args.source/"shards").glob("*/records.jsonl")):
        current=None
        with path.open() as stream:
            for line in stream:
                r=json.loads(line)
                if r["type"]=="step":
                    if current is None:
                        current=r["episode_id"]
                        count,total,last_frames=0,0,0
                        initial=[r["seaquest"]["before"]["x"],r["seaquest"]["before"]["y"]]
                        first_fire=first_move=first_reward=None
                        counts=dict(low_oxygen_decisions=0,normal_oxygen_decisions=0,unclassified_decisions=0,
                                    oxygen_pixel_checks=0,oxygen_pixel_matches=0,positive_reward_decisions=0)
                        previous=None
                    if current!=r["episode_id"] or r["decision"]!=count or not 0<=r["action"]<18:
                        raise ValueError("Action trace is not contiguous or action mapping is invalid")
                    if r["game"]!="Seaquest" or r["epsilon"]!=cfg["epsilon"] or r["controllers"]!=[r["controller"]] or r["schedule_kind"]!="solo":
                        raise ValueError("Solo evaluation protocol changed")
                    seed=r["seeds"]["environment"]
                    if r["seeds"]!={"environment":seed,"exploration":seed+1000000,"schedule":seed+2000000}:
                        raise ValueError("Episode random seeds differ")
                    before,after=r["seaquest"]["before"],r["seaquest"]["after"]
                    if before["oxygen_context"]!=context(before) or after["oxygen_context"]!=context(after):
                        raise ValueError("Oxygen context is inconsistent")
                    fields=("oxygen_raw","x","y","crash","collected_divers_raw","oxygen_context")
                    if previous and any(previous[k]!=before[k] for k in fields):
                        raise ValueError("State changed between decisions")
                    if not 0<r["frames"]-last_frames<=4:
                        raise ValueError("Episode clock changed")
                    if ("oxygen_pixel_match" in after)!=(count%cfg["pixel_stride"]==0):
                        raise ValueError("Oxygen sampling schedule changed")
                    if "oxygen_pixel_match" in after:
                        if after["oxygen_pixel_match"]!=(after["oxygen_white_pixels"]==min(after["oxygen_raw"],63)):
                            raise ValueError("Oxygen pixel comparison differs")
                        counts["oxygen_pixel_checks"]+=1
                        counts["oxygen_pixel_matches"]+=after["oxygen_pixel_match"]
                    key={"low":"low_oxygen_decisions","normal":"normal_oxygen_decisions","unclassified":"unclassified_decisions"}[before["oxygen_context"]]
                    counts[key]+=1
                    if r["action"] in (1,10,11,12,13,14,15,16,17) and first_fire is None:
                        first_fire=count
                    if [after["x"],after["y"]]!=initial and first_move is None:
                        first_move=count
                    if r["reward"]>0:
                        counts["positive_reward_decisions"]+=1
                        if first_reward is None:
                            first_reward=count
                    max_reward=max(max_reward,abs(r["reward"]))
                    total+=r["reward"]
                    count+=1
                    total_steps+=1
                    last_frames=r["frames"]
                    previous=after
                    last=r
                elif r["type"]=="episode":
                    if current!=r["episode_id"] or current in seen or r["return_"]!=total or r["decisions"]!=count or not r["done"] or not last["done"]:
                        raise ValueError("Episode summary differs from its full trace")
                    if any(r[k]!=last[k] for k in ("frames","lives","termination_reason")):
                        raise ValueError("Episode terminal state differs")
                    diagnostic=dict(counts,initial_xy=initial,first_fire_decision=first_fire,
                        first_movement_decision=first_move,first_positive_reward_decision=first_reward)
                    if r["diagnostics"]!=diagnostic:
                        raise ValueError("Startup or oxygen diagnostic counters differ")
                    indexed=episodes[current]
                    if any(indexed[k]!=v for k,v in r.items()):
                        raise ValueError("Portable episode differs from raw summary")
                    checks+=counts["oxygen_pixel_checks"]
                    matches+=counts["oxygen_pixel_matches"]
                    seen.add(current)
                    current=None
                else:
                    raise ValueError("Unexpected event in a solo trace")
        if current is not None:
            raise ValueError("Unfinished solo episode")
    if seen!=set(episodes):
        raise ValueError("Missing full episode traces")
    copy_checks=0
    for path in (args.source/"controls").glob("*-records.jsonl"):
        hashes={}
        with path.open() as stream:
            for line in stream:
                r=json.loads(line)
                if r["type"]=="step":
                    h=hashes.setdefault(r["condition"],hashlib.sha256())
                    physics={k:r[k] for k in ("decision","action","reward","lives","frames","done","observation_sha256","seaquest")}
                    h.update(json.dumps(physics,sort_keys=True).encode())
        if len(hashes)!=5 or len({h.hexdigest() for h in hashes.values()})!=1:
            raise ValueError("Identical-copy control traces differ")
        copy_checks+=4
    result=dict(passed=True,solo_episodes=len(seen),solo_decisions=total_steps,oxygen_pixel_checks=checks,
        oxygen_pixel_matches=matches,identical_trace_comparisons=copy_checks,
        exposed_copy_comparisons=sum(v["exposed"] for a in meta["validation"]["agents"].values() for v in a["copy"].values()),
        snapshot_replay_tests=sum(a["replay"]["passed"] for a in meta["validation"]["agents"].values()),
        max_absolute_single_decision_reward=max_reward,
        checks="Artifact hashes; full 75-episode grid; 18-action indices; original seeds and solo rule; clock continuity; oxygen continuity/pixel counters; startup diagnostics; unclipped return totals; terminal states; identical-copy physics digests")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()

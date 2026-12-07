"""Independently reconcile MsPacman clocks, schedules, observations and rewards."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path


AXES={0:(0,0),1:(0,0),2:(0,-1),3:(1,0),4:(-1,0),5:(0,1),6:(1,-1),7:(-1,-1),8:(1,1),9:(-1,1)}


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def groups(path):
    key,rows=None,[]
    with path.open() as f:
        for line in f:
            row=json.loads(line)
            if key is not None and row["episode_id"]!=key:
                yield rows;rows=[]
            key=row["episode_id"];rows.append(row)
    if rows:yield rows


def check(rows, config, environment, plan_hash, control=False):
    steps=[r for r in rows if r["type"]=="step"]
    ends=[r for r in rows if r["type"]=="episode"]
    if len(ends)!=1 or not steps:raise ValueError("Missing trajectory summary")
    first,end=rows[0],ends[0]
    order,k=first["controllers"],first["interval"]
    mapping=environment["action_mapping"]
    digest=hashlib.sha256();obs=first["initial_observation_sha256"]
    frames=first["initial_status"]["frames"];lives=first["initial_status"]["lives"]
    observations={r["decision"]:r for r in rows if r["type"]=="observation"}
    if len(observations)!=sum(r["type"]=="observation" for r in rows):raise ValueError("Duplicate observation")
    stride=0 if control else config["observation_stride"]
    if set(observations)!=(set(range(0,len(steps),stride)) if stride else set()):raise ValueError("Wrong observation sampling boundaries")
    counts=Counter();greedy=Counter();last=None
    for d,row in enumerate(steps):
        active=order[(d//k)%len(order)]
        if (row["decision"]!=d or row["controller"]!=active or row["study_plan_sha256"]!=plan_hash
                or str(row["action"]) not in mapping or not 0<row["frames"]-frames<=4 or (d and steps[d-1]["done"])):
            raise ValueError("Invalid clock, action, controller or provenance")
        if d in observations:
            sample=observations[d]
            if sample["observation_sha256"]!=obs or sample["controller"]!=active or set(sample["greedy_actions"])!=set(config["candidate_agents"]):
                raise ValueError("Shared-observation sample differs")
            for a in config["candidate_agents"]:
                if str(sample["greedy_actions"][a]) not in mapping:raise ValueError("Invalid greedy action")
            for a,b in itertools.combinations(config["candidate_agents"],2):
                ga,gb=(sample["greedy_actions"][c] for c in (a,b))
                va,vb=(AXES[mapping[str(g)]] for g in (ga,gb))
                p=f"{a}-{b}:"
                greedy[p+"samples"]+=1;greedy[p+"disagreement"]+=ga!=gb
                greedy[p+"opposed_horizontal"]+=va[0]*vb[0]<0
                greedy[p+"opposed_vertical"]+=va[1]*vb[1]<0
        intent=AXES[mapping[str(row["action"])]]
        if last is not None:
            counts["requested_x_reversals"]+=intent[0]*last[0]<0
            counts["requested_y_reversals"]+=intent[1]*last[1]<0
        counts["decisions"]+=1;counts["positive_reward_decisions"]+=row["reward"]>0
        counts["life_losses"]+=max(0,lives-row["lives"])
        digest.update(json.dumps({f:row[f] for f in ("decision","action","reward","lives","frames","done","observation_sha256")},sort_keys=True).encode())
        frames,lives,obs,last=row["frames"],row["lives"],row["observation_sha256"],intent
    if (end["return_"]!=sum(r["reward"] for r in steps) or end["decisions"]!=len(steps)
            or end["trace_sha256"]!=digest.hexdigest() or any(end[f]!=steps[-1][f] for f in ("frames","lives","done","termination_reason"))):
        raise ValueError("Summary and trajectory disagree")
    if not end["done"] and (not control or len(steps)!=config["control_horizon"]):raise ValueError("Incomplete full game")
    events={r["decision"]:r for r in rows if r["type"]=="handoff"}
    expected=[d for d in range(1,len(steps)) if steps[d-1]["controller"]!=steps[d]["controller"]]
    if len(events)!=sum(r["type"]=="handoff" for r in rows) or set(events)!=set(expected):raise ValueError("Wrong handoff boundaries")
    losses=terminations=0
    for d in expected:
        event=events[d];window=steps[d:d+config["event_window"]]
        loss=any(s["lives"]<steps[d-1]["lives"] for s in window)
        done=any(s["done"] for s in window)
        censored=len(window)<config["event_window"] and not done
        if (event["source"]!=steps[d-1]["controller"] or event["target"]!=steps[d]["controller"] or event["life_loss"]!=loss
                or event["terminated"]!=done or event["return"]!=sum(s["reward"] for s in window)
                or bool(event.get("censored"))!=censored or event["remaining"]!=config["event_window"]-len(window)):
            raise ValueError("Wrong post-handoff window")
        if not censored:losses+=loss;terminations+=done
    if (end["handoffs"],end["life_loss_windows"],end["termination_windows"])!=(len(expected),losses,terminations):raise ValueError("Handoff event totals differ")
    return dict(summary=end,counts=dict(counts),greedy=dict(greedy),samples=len(observations))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    meta=json.loads((args.source/"run.json").read_text());c=meta["configuration"]
    if meta["status"]!="complete":raise ValueError("Require completed cohort")
    for name,h in meta["output_sha256"].items():
        if sha(args.source/name)!=h:raise ValueError("Raw artifact changed: "+name)
    valid=meta["validation"]
    if not valid["passed"] or sha(args.source/"controls/records.jsonl")!=valid["records_sha256"]:raise ValueError("Control report changed")
    cases={}
    for episode in groups(args.source/"controls/records.jsonl"):
        checked=check(episode,c,meta["environment"],meta["plan_sha256"],True)
        end=checked["summary"];agent=end["condition"].split("-")[1]
        cases.setdefault((agent,end["seeds"]["environment"]),[]).append(checked)
    copies=replays=0
    for r in valid["agents"]:
        group=cases[r["agent"],r["seed"]]
        if not r["eligible"]:
            if len(group)!=1 or group[0]["summary"]["decisions"]>200:raise ValueError("Ineligible control differs")
            continue
        if len(group)!=5 or {g["summary"]["trace_sha256"] for g in group}!={r["trace_sha256"]}:raise ValueError("Copy controls differ")
        if not r["replay"]["passed"]:raise ValueError("Snapshot replay failed")
        copies+=4;replays+=1
    if copies!=12 or replays!=3:raise ValueError("Incomplete copy/snapshot controls")
    indexed={r["episode_id"]:r for r in map(json.loads,(args.source/"episodes.jsonl").read_text().splitlines())}
    seen=set();metrics=[];decisions=samples=0
    for path in sorted((args.source/"shards").glob("*/records.jsonl")):
        for episode in groups(path):
            r=check(episode,c,meta["environment"],meta["plan_sha256"])
            key=r["summary"]["episode_id"]
            if key in seen or key not in indexed or any(indexed[key][f]!=v for f,v in r["summary"].items()):raise ValueError("Compact outcome differs from raw record")
            seen.add(key);decisions+=r["counts"]["decisions"];samples+=r["samples"]
            metrics.append(dict(episode_id=key,condition=r["summary"]["condition"],seed=r["summary"]["seeds"]["environment"],
                counts=r["counts"],greedy=r["greedy"],samples=r["samples"]))
    if seen!=set(indexed):raise ValueError("Missing raw episodes")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"diagnostic-episodes.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in metrics))
    report=dict(passed=True,episodes=len(seen),decisions=decisions,shared_observations=samples,
        identical_copy_comparisons=copies,snapshot_replays=replays,
        checks="Artifact hashes, clocks, actual controller assignments, requested actions, shared input hashes, rewards, termination, copy digests and post-handoff windows")
    (args.output/"trace-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":main()

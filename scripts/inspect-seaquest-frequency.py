"""Summarize immutable Seaquest traces without replay or new policy outcomes."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


# ALE action-index convention, verified against the environment's identity map.
ACTIONS = [(0,0,0),(0,0,1),(0,-1,0),(1,0,0),(-1,0,0),(0,1,0),
           (1,-1,0),(-1,-1,0),(1,1,0),(-1,1,0),(0,-1,1),(1,0,1),
           (-1,0,1),(0,1,1),(1,-1,1),(-1,-1,1),(1,1,1),(-1,1,1)]


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def conditions(config):
    return ["solo-"+a for a in config["agents"]]+[
        f"periodic-{a}-{b}-K{k}" for a,b in itertools.combinations(config["agents"],2)
        for k in config["intervals"]]


def groups(path, names):
    markers=[f'"condition": "{name}",'.encode() for name in names]
    current,rows=None,[]
    with path.open("rb") as f:
        for line in f:
            if not any(marker in line for marker in markers):
                continue
            row=json.loads(line)
            if current is not None and row["episode_id"]!=current:
                yield rows
                rows=[]
            current=row["episode_id"]
            rows.append(row)
    if rows:
        yield rows


def summarize(rows, config):
    steps=[r for r in rows if r["type"]=="step"]
    ends=[r for r in rows if r["type"]=="episode"]
    if len(ends)!=1 or sum(r["reward"] for r in steps)!=ends[0]["return_"]:
        raise ValueError("Trace return does not match summary")
    counts=Counter()
    hist=Counter()
    action_counts=Counter()
    depth=Counter()
    load=Counter()
    life_events=[]
    last_intent=last_motion=None
    life_score=0.
    life_start=0
    phases={k:dict(decisions=0,reward=0.,life_losses=0) for k in ("first10","later90")}
    previous_lives=steps[0]["lives"]
    for d,r in enumerate(steps):
        if r["decision"]!=d:
            raise ValueError("Noncontiguous trace")
        before,after=r["seaquest"]["before"],r["seaquest"]["after"]
        x,y,fire=ACTIONS[r["action"]]
        action_counts[f"{r['controller']}:{r['action']}"]+=1
        counts["decisions"]+=1
        counts["fire_requests"]+=fire
        counts["up_requests"]+=y<0
        counts["down_requests"]+=y>0
        counts["horizontal_requests"]+=x!=0
        counts["positive_reward_decisions"]+=r["reward"]>0
        counts["negative_reward_decisions"]+=r["reward"]<0
        hist[str(r["reward"])]+=1
        if last_intent:
            counts["requested_x_reversals"]+=x*last_intent[0]<0
            counts["requested_y_reversals"]+=y*last_intent[1]<0
        last_intent=(x,y)
        loss=max(0,previous_lives-r["lives"])
        phase=phases["first10" if d%100<10 else "later90"]
        phase["decisions"]+=1
        phase["reward"]+=r["reward"]
        phase["life_losses"]+=loss
        life_score+=r["reward"]
        if loss:
            life_events.append(dict(decision=d,loss=loss,decisions=d+1-life_start,reward=life_score,
                oxygen_before=before["oxygen_raw"],y_before=before["y"],divers_before=before["collected_divers_raw"],
                low_in_last10=any(s["seaquest"]["before"]["oxygen_context"]=="low" for s in steps[max(0,d-9):d+1])))
            life_start=d+1;life_score=0.
        previous_lives=r["lives"]
        active=before["crash"]==0 and after["crash"]==0 and not loss
        if not active:
            last_motion=None
            continue
        counts["position_proxy_decisions"]+=1
        dy=after["y"]-before["y"]
        dx=after["x"]-before["x"]
        region="surface" if before["y"]<=config["surface_y_proxy"] else "shallow" if before["y"]<=78 else "middle" if before["y"]<=110 else "deep" if before["y"]<=141 else "other"
        depth[region]+=1
        load[str(before["collected_divers_raw"])]+=1
        counts["six_diver_proxy_decisions"]+=before["collected_divers_raw"]==6
        if max(abs(dx),abs(dy))<=config["maximum_contiguous_motion_pixels"]:
            motion=(int(np.sign(dx)),int(np.sign(dy)))
            counts["motion_samples"]+=1
            counts["stationary_decisions"]+=dx==0 and dy==0
            counts["absolute_x_motion"]+=abs(dx)
            counts["absolute_y_motion"]+=abs(dy)
            if last_motion:
                counts["actual_x_reversals"]+=motion[0]*last_motion[0]<0
                counts["actual_y_reversals"]+=motion[1]*last_motion[1]<0
            last_motion=motion
        else:
            counts["motion_discontinuities"]+=1
            last_motion=None
        if before["y"]>config["surface_y_proxy"]>=after["y"]:
            counts["surface_entry_proxy"]+=1
        delta=after["collected_divers_raw"]-before["collected_divers_raw"]
        if 0<=before["collected_divers_raw"]<=6 and 0<=after["collected_divers_raw"]<=6:
            if delta>0:
                counts["diver_increase_proxy"]+=delta
            elif delta<0 and min(before["y"],after["y"])<=config["near_surface_y_proxy"]:
                counts["near_surface_diver_decrease_proxy"]+=1
                counts["six_to_lower_near_surface_proxy"]+=before["collected_divers_raw"]==6
    first=rows[0]
    return dict(episode_id=first["episode_id"],condition=first["condition"],seed=first["seeds"]["environment"],
        controllers=first["controllers"],return_=ends[0]["return_"],counts=dict(counts),reward_histogram=dict(hist),
        requested_actions=dict(action_counts),depth=dict(depth),diver_load=dict(load),life_events=life_events,phases=phases)


def statistics(rows, config):
    rng=np.random.default_rng(config["bootstrap_seed"])
    n=config["environment_seed_blocks"]
    indices=rng.integers(0,n,(config["bootstrap_repetitions"],n))
    summaries={}
    for name in conditions(config):
        group=sorted([r for r in rows if r["condition"]==name],key=lambda r:r["seed"])
        if [r["seed"] for r in group]!=list(range(config["environment_seed_start"],config["environment_seed_start"]+n)):
            raise ValueError("Incomplete diagnostic cohort: "+name)
        totals=Counter()
        for r in group:
            totals.update(r["counts"])
        duration=totals["decisions"]/n
        score=sum(r["return_"] for r in group)/n
        reward_events=totals["positive_reward_decisions"]
        summaries[name]=dict(mean_return=score,mean_decisions=duration,reward_per_1000_decisions=1000*score/duration,
            positive_reward_events_per_1000=1000*reward_events/totals["decisions"],
            mean_positive_reward=sum(r["return_"] for r in group)/reward_events if reward_events else None,
            totals=dict(totals),depth=dict(sum((Counter(r["depth"]) for r in group),Counter())),
            diver_load=dict(sum((Counter(r["diver_load"]) for r in group),Counter())))
    comparisons=[]
    for a,b in itertools.combinations(config["agents"],2):
        names=[f"periodic-{a}-{b}-K{k}" for k in config["intervals"]]
        groups_=[sorted([r for r in rows if r["condition"]==name],key=lambda r:r["seed"]) for name in names]
        if any(x["controllers"]!=y["controllers"] for x,y in zip(*groups_)):
            raise ValueError("Initial controllers differ between K1 and K100")
        d=np.asarray([y["return_"]-x["return_"] for x,y in zip(*groups_)])
        boots=d[indices].mean(1)
        adjusted=np.quantile(boots,[.05/6,1-.05/6]).tolist()
        one,hundred=[summaries[name] for name in names]
        d1,d100=one["mean_decisions"],hundred["mean_decisions"]
        r1,r100=one["reward_per_1000_decisions"]/1000,hundred["reward_per_1000_decisions"]/1000
        comparisons.append(dict(pair=[a,b],mean_k100_minus_k1=float(d.mean()),family_ci=adjusted,
            pointwise_ci=np.quantile(boots,[.025,.975]).tolist(),
            duration_component=(d100-d1)*(r100+r1)/2,rate_component=(r100-r1)*(d100+d1)/2))
    return dict(conditions=summaries,direct_comparisons=comparisons,
        interpretation="Exploratory three-contrast family; same environment/exploration seeds and initial agent within each comparison. Duration/rate decomposition is an arithmetic identity, not a causal mediation analysis.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--settings",type=Path,default=Path("configs/seaquest-frequency-inspection.json"))
    args=p.parse_args()
    config=json.loads(args.settings.read_text())
    source=Path(config["source"])
    meta=json.loads((source/"run.json").read_text())
    if meta["status"]!="complete":
        raise ValueError("Require completed source")
    output=Path(config["output"])
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted((source/"shards").glob("full-*/records.jsonl")):
        if sha(path)!=meta["output_sha256"][str(path.relative_to(source))]:
            raise ValueError("Source trace changed")
        for episode in groups(path,conditions(config)):
            rows.append(summarize(episode,config))
        print(json.dumps(dict(shard=path.parent.name,episodes=len(rows))),flush=True)
    stats=statistics(rows,config)
    (output/"episodes.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    (output/"statistics.json").write_text(json.dumps(stats,indent=2)+"\n")
    (output/"provenance.json").write_text(json.dumps(dict(settings=config,settings_sha256=sha(args.settings),
        source_run_sha256=sha(source/"run.json"),implementation_sha256=sha(Path(__file__)),
        episodes=len(rows),decisions=sum(r["counts"]["decisions"] for r in rows)),indent=2)+"\n")


if __name__=="__main__":
    main()

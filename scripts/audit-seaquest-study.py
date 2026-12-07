"""Independent reconciliation of full-game, snapshot-control and paired traces."""

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def groups(path):
    current,buffer=None,[]
    with path.open() as f:
        for line in f:
            row=json.loads(line)
            if current is not None and row["episode_id"]!=current:
                yield buffer
                buffer=[]
            current=row["episode_id"]
            buffer.append(row)
    if buffer:
        yield buffer


def context(f):
    if f["crash"] or not 46<f["y"]<=141 or not 1<=f["oxygen_raw"]<=64:
        return "unclassified"
    return "low" if f["oxygen_raw"]<=16 else "normal"


def initial_diagnostics(first):
    return dict(first_fire_decision=None,first_movement_decision=None,first_positive_reward_decision=None,
        initial_xy=[first["x"],first["y"]],low_oxygen_decisions=0,normal_oxygen_decisions=0,unclassified_decisions=0,
        oxygen_pixel_checks=0,oxygen_pixel_matches=0,positive_reward_decisions=0)


def scan(steps,start,frames,controller,diagnostics=None,previous=None):
    if not steps:
        raise ValueError("Missing trajectory")
    diag=copy.deepcopy(diagnostics) if diagnostics is not None else initial_diagnostics(steps[0]["seaquest"]["before"])
    digest=hashlib.sha256()
    for i,r in enumerate(steps):
        if r["decision"]!=start+i or (i and steps[i-1]["done"]) or not 0<=r["action"]<18:
            raise ValueError("Noncontiguous trajectory or invalid action")
        if r["controller"]!=controller(start+i) or not 0<r["frames"]-frames<=4:
            raise ValueError("Wrong controller or episode clock")
        before,after=r["seaquest"]["before"],r["seaquest"]["after"]
        keys=("oxygen_raw","x","y","crash","collected_divers_raw","oxygen_context")
        if previous and any(previous[k]!=before[k] for k in keys):
            raise ValueError("State changed between requested actions")
        if before["oxygen_context"]!=context(before) or after["oxygen_context"]!=context(after):
            raise ValueError("Incorrect oxygen context")
        if ("oxygen_pixel_validation" in after)!=((start+i)%25==0):
            raise ValueError("Oxygen sampling schedule differs")
        if "oxygen_pixel_validation" in after:
            pixel=after["oxygen_pixel_validation"]
            expected=pixel["known_palette"] and pixel["contiguous"] and 0<=pixel["oxygen_raw"]<=64 and pixel["pixel_width"]==min(pixel["oxygen_raw"],63)
            if pixel["matches"]!=expected or after["oxygen_pixel_match"]!=pixel["matches"]:
                raise ValueError("Inconsistent corrected pixel measurement")
            diag["oxygen_pixel_checks"]+=1
            diag["oxygen_pixel_matches"]+=int(expected)
        key={"low":"low_oxygen_decisions","normal":"normal_oxygen_decisions","unclassified":"unclassified_decisions"}[before["oxygen_context"]]
        diag[key]+=1
        if diag["first_fire_decision"] is None and r["action"] in (1,10,11,12,13,14,15,16,17):
            diag["first_fire_decision"]=start+i
        if diag["first_movement_decision"] is None and [after["x"],after["y"]]!=diag["initial_xy"]:
            diag["first_movement_decision"]=start+i
        if r["reward"]>0:
            diag["positive_reward_decisions"]+=1
            if diag["first_positive_reward_decision"] is None:
                diag["first_positive_reward_decision"]=start+i
        physics={k:r[k] for k in ("decision","action","reward","lives","frames","done","observation_sha256","seaquest")}
        digest.update(json.dumps(physics,sort_keys=True).encode())
        frames,previous=r["frames"],after
    return diag,digest.hexdigest()


def check_rollout(rows,start,frames,controller,horizon=None,initial_previous=None,initial_lives=None,diagnostics=None,previous=None):
    steps=[r for r in rows if r["type"]=="step"]
    ends=[r for r in rows if r["type"]=="episode"]
    if len(ends)!=1:
        raise ValueError("Missing or repeated trajectory summary")
    diag,digest=scan(steps,start,frames,controller,diagnostics,previous)
    end=ends[0]
    if end["decisions"]!=len(steps) or end["return_"]!=sum(r["reward"] for r in steps) or end["diagnostics"]!=diag:
        raise ValueError("Trajectory and summary disagree")
    if any(end[k]!=steps[-1][k] for k in ("frames","lives","done","termination_reason")):
        raise ValueError("Terminal state differs")
    if horizon is None and not end["done"]:
        raise ValueError("Full episode ended prematurely")
    if horizon is not None and len(steps)!=horizon and not end["done"]:
        raise ValueError("Continuation ended before its horizon")
    expected={}
    last=initial_previous
    for i,r in enumerate(steps):
        if last is not None and last!=r["controller"]:
            expected[start+i]=(last,r["controller"],i)
        last=r["controller"]
    events=[r for r in rows if r["type"]=="handoff"]
    if len(events)!=len(expected) or {r["decision"] for r in events}!=set(expected):
        raise ValueError("Handoff event grid differs")
    losses=terminations=0
    for event in events:
        source,target,i=expected[event["decision"]]
        window=steps[i:i+10]
        prev_lives=steps[i-1]["lives"] if i else initial_lives
        loss=False
        for point in window:
            if prev_lives is not None:
                loss|=point["lives"]<prev_lives
            prev_lives=point["lives"]
        terminated=any(r["done"] for r in window)
        if (event["source"]!=source or event["target"]!=target or event["return"]!=sum(r["reward"] for r in window)
                or event["remaining"]!=10-len(window) or event["life_loss"]!=loss or event["terminated"]!=terminated):
            raise ValueError("Handoff consequence window differs from requested actions")
        if bool(event.get("censored",False))!=(len(window)<10 and not end["done"]):
            raise ValueError("Handoff censoring flag differs")
        losses+=loss
        terminations+=terminated
    if end["handoffs"]!=len(expected) or end["life_loss_windows"]!=losses or end["termination_windows"]!=terminations:
        raise ValueError("Handoff summary counters differ")
    if "trace_sha256" in end and end["trace_sha256"]!=digest:
        raise ValueError("Physics digest differs")
    return dict(steps=len(steps),digest=digest,summary=end,diagnostics=diag)


def branches(rows):
    current=[]
    for row in rows:
        if row["type"]=="branch_start":
            if current:
                raise ValueError("Nested branch")
            current=[row]
        elif current:
            current.append(row)
            if row["type"]=="branch_end":
                yield current
                current=[]
    if current:
        raise ValueError("Incomplete branch")


def audit_controls(root,meta):
    cfg=meta["configuration"]
    validation=meta["validation"]
    path=root/"controls/records.jsonl"
    if sha(path)!=validation["records_sha256"]:
        raise ValueError("Control trace changed")
    expected={(r["source"],r["seed"]):r for r in validation["paired_controls"]}
    paired_count=full_count=0
    for rows in groups(path):
        first=rows[0]
        source=first["source"]
        seed=first["seeds"]["environment"]
        result=expected[source,seed]
        prefix=[r for r in rows if r.get("phase")=="prefix" and r["type"]=="step"]
        diag,_=scan(prefix,0,0,lambda _:source)
        if not result["eligible"]:
            if not prefix[-1]["done"]:
                raise ValueError("Ineligible control did not end")
            continue
        if len(prefix)!=cfg["tau"] or prefix[-1]["done"]:
            raise ValueError("Control does not reach tau alive")
        if sha(root/"controls"/result["snapshot_file"])!=result["snapshot_sha256"]:
            raise ValueError("Control snapshot changed")
        traces=[]
        starts=[]
        for index,part in enumerate(branches(rows)):
            start=part[0]
            starts.append(start)
            receiver=(source,source+"-copy",source)[index]
            if start["branch"]!=receiver or start["observation_sha256"]!=prefix[-1]["observation_sha256"]:
                raise ValueError("Wrong control branch")
            outcome=check_rollout(part[1:-1],cfg["tau"],prefix[-1]["frames"],lambda _,r=receiver:r,
                cfg["horizon"],source if receiver!=source else None,prefix[-1]["lives"],diag,prefix[-1]["seaquest"]["after"])
            traces.append(outcome["digest"])
        fields=("status","observation_sha256","native_sha256","external_rng_sha256","decisions")
        if len(traces)!=3 or len(set(traces))!=1 or traces[0]!=result["trace_sha256"] or any(any(s[k]!=starts[0][k] for k in fields) for s in starts):
            raise ValueError("Restored/durable controls differ from untouched trajectory")
        paired_count+=1
        full={}
        for row in rows:
            if row.get("phase")=="control-full":
                full.setdefault(row["condition"],[]).append(row)
        hashes=[]
        for name,part in full.items():
            order=part[0]["controllers"]
            k=part[0]["interval"]
            callback=lambda d,o=order,k=k:o[(d//k)%len(o)]
            checked=check_rollout(part,0,0,callback,1100)
            if "-K0-" not in name:
                if checked["summary"]["handoffs"]<1:
                    raise ValueError("Copy control never switched")
                full_count+=1
            hashes.append(checked["digest"])
        if full and (len(full)!=9 or len(set(hashes))!=1):
            raise ValueError("Periodic copy controls differ")
    if paired_count<3 or full_count!=24:
        raise ValueError("Incomplete controls")
    return dict(passed=True,eligible_midgame_states=paired_count,midgame_copy_comparisons=paired_count,
                durable_replays=paired_count,periodic_copy_comparisons=full_count)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("results/seaquest-switching-final"))
    parser.add_argument("--output",type=Path,default=Path("data/seaquest-switching-final/trace-audit.json"))
    parser.add_argument("--controls-only",action="store_true")
    args=parser.parse_args()
    meta=json.loads((args.source/"run.json").read_text())
    if not meta.get("validation",{}).get("passed"):
        raise ValueError("No completed control gate")
    control=audit_controls(args.source,meta)
    if args.controls_only:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(control,indent=2)+"\n")
        print(json.dumps(control));return
    if meta["status"]!="complete":
        raise ValueError("Final collection is incomplete")
    for name,digest in meta["output_sha256"].items():
        if sha(args.source/name)!=digest:
            raise ValueError("Artifact changed: "+name)
    cfg=meta["configuration"]
    expected={}
    for i in range(cfg["full_game_seed_blocks"]):
        seed=cfg["full_game_seed_start"]+i
        for a in cfg["agents"]:
            expected[f"solo-{a}:{seed}:0"]=([a],1000,False)
        for p,pair in enumerate(itertools.combinations(cfg["agents"],2)):
            for k,interval in enumerate(cfg["intervals"]):
                reverse=bool((i+p+k)%2)
                order=list(reversed(pair)) if reverse else list(pair)
                expected[f"periodic-{pair[0]}-{pair[1]}-K{interval}:{seed}:{int(reverse)}"]=(order,interval,reverse)
    indexed={r["episode_id"]:r for r in read(args.source/"episodes.jsonl")}
    if set(indexed)!=set(expected):
        raise ValueError("Incomplete full-game grid")
    seen=set();full_steps=0
    for path in sorted((args.source/"shards").glob("full-*/records.jsonl")):
        for rows in groups(path):
            key=rows[0]["episode_id"]
            order,k,reverse=expected[key]
            if any(r.get("study_plan_sha256")!=meta["plan_sha256"] for r in rows):
                raise ValueError("Full-game raw record has the wrong study plan")
            if key in seen or any(r.get("controllers")!=order or r.get("reversed")!=reverse for r in rows):
                raise ValueError("Unexpected or duplicated full-game controller context")
            checked=check_rollout(rows,0,0,lambda d,o=order,k=k:o[(d//k)%len(o)])
            if any(indexed[key][f]!=v for f,v in checked["summary"].items() if f!="study_plan_sha256"):
                raise ValueError("Portable episode differs from raw trace")
            full_steps+=checked["steps"];seen.add(key)
    if seen!=set(expected):
        raise ValueError("Missing raw full episode")
    bank={r["episode_id"]:r for r in read(args.source/"bank.jsonl")}
    paired={r["episode_id"]:r for r in read(args.source/"paired.jsonl")}
    seen_bank=set();prefix_steps=branch_steps=branch_count=0
    for path in sorted((args.source/"shards").glob("paired-*/records.jsonl")):
        for rows in groups(path):
            key=rows[0]["episode_id"];state=bank[key];source=state["source"]
            if any(r.get("study_plan_sha256")!=meta["plan_sha256"] for r in rows):
                raise ValueError("Paired raw record has the wrong study plan")
            if key in seen_bank:
                raise ValueError("Repeated source episode")
            seen_bank.add(key)
            pre=[r for r in rows if r["type"]=="step" and r["phase"]=="prefix"]
            diag,_=scan(pre,0,0,lambda _:source)
            prefix_steps+=len(pre)
            eligibility=[r for r in rows if r["type"]=="eligibility"]
            if len(eligibility)!=1 or eligibility[0]["eligible"]!=state["eligible"] or state["prefix_return"]!=sum(r["reward"] for r in pre):
                raise ValueError("Source eligibility or prefix return differs")
            if not state["eligible"]:
                if not pre[-1]["done"] or key in paired:
                    raise ValueError("Ineligible source has continuation")
                continue
            if len(pre)!=cfg["tau"] or pre[-1]["done"] or sha(args.source/state["snapshot_file"])!=state["snapshot_sha256"]:
                raise ValueError("Invalid saved handoff state")
            if state["oxygen_context"]!=(state["features"]["oxygen_context"] if state["oxygen_pixels"]["matches"] else "unclassified"):
                raise ValueError("Handoff oxygen context differs")
            receivers=set()
            for part in branches(rows):
                start=part[0];receiver=start["branch"]
                if receiver in receivers or receiver not in cfg["agents"]:
                    raise ValueError("Invalid receiver grid")
                if any(start[f]!=state[f] for f in ("observation_sha256","status","native_sha256","external_rng_sha256")) or start["decisions"]!=cfg["tau"]:
                    raise ValueError("Branch starting state is not exactly matched")
                checked=check_rollout(part[1:-1],cfg["tau"],pre[-1]["frames"],lambda _,a=receiver:a,
                    cfg["horizon"],source if receiver!=source else None,pre[-1]["lives"],diag,pre[-1]["seaquest"]["after"])
                outcome=paired[key]["outcomes"][receiver]
                if any(outcome[f]!=checked["summary"][f] for f in outcome):
                    raise ValueError("Paired indexed outcome differs from raw branch")
                branch_count+=1;branch_steps+=checked["steps"];receivers.add(receiver)
            if receivers!=set(cfg["agents"]):
                raise ValueError("Missing receiver")
    if seen_bank!=set(bank):
        raise ValueError("Missing source traces")
    report=dict(passed=True,controls=control,full_episodes=len(seen),full_decisions=full_steps,
        paired_attempts=len(bank),eligible_states=len(paired),continuation_branches=branch_count,
        prefix_decisions=prefix_steps,continuation_decisions=branch_steps,
        checks="File/snapshot hashes; complete fixed grids; clocks, actual controllers, handoff windows and diagnostic counters; exact restored input/native/RNG states; return totals; raw-to-portable reconciliation")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()

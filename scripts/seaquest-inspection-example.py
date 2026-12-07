"""Export one explicitly selected shared-input action-conflict illustration."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from switching.config import load_checkpoints
from switching.policies import ALEEnvironment, TorchPolicy, load_upstream
from switching.runner import observation_hash


def main():
    import torch
    from PIL import Image
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",type=Path,default=Path("results/seaquest-frequency-replay"))
    p.add_argument("--output",type=Path,default=Path("data/seaquest-frequency-inspection"))
    args=p.parse_args()
    spec=importlib.util.spec_from_file_location("replay_helpers","scripts/replay-seaquest-frequency.py")
    replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    h=replay.helpers()
    meta=json.loads((args.replay/"run.json").read_text())
    if meta["status"]!="complete" or meta["pilot"]:
        raise ValueError("Require final exact replay")
    cohort=[json.loads(l) for l in (args.replay/"episodes.jsonl").read_text().splitlines()]
    candidates=[]
    vertical=np.asarray([d[1] for d in h.ACTIONS])
    for row in cohort:
        if row["condition"]!="solo-seed0":
            continue
        if h.sha(args.replay/row["telemetry"])!=row["telemetry_sha256"]:
            raise ValueError("Telemetry changed")
        with np.load(args.replay/row["telemetry"]) as data:
            samples=data["rows"]
        for point in samples:
            if not (point[5]==6 and point[6]==0 and 46<point[3]<=141):
                continue
            directions=vertical[point[9:12]]
            if directions[0]<0 and (directions[1:]>0).any():
                priority=0 if (directions[1:]>0).all() else 1
                candidates.append((priority,row["seed"],int(point[0]),row,point))
    candidates.sort(key=lambda r:r[:3])
    original=load_upstream(Path("third_party/atari-agents"))
    entries=load_checkpoints(Path("configs/seaquest-checkpoints.json"))
    policies={a:TorchPolicy(original,entries[a],18) for a in meta["settings"]["agents"]}
    root=Path(meta["settings"]["source"])
    original_meta=json.loads((root/"run.json").read_text())
    for priority,seed,d,row,point in candidates:
        path=root/"shards"/f"full-{5*((seed-160000)//5):04}"/"records.jsonl"
        if h.sha(path)!=original_meta["output_sha256"][str(path.relative_to(root))]:
            raise ValueError("Original action trace changed")
        trace=next(r for r in h.groups(path,["solo-seed0"]) if r[0]["episode_id"]==row["episode_id"])
        steps=[r for r in trace if r["type"]=="step"]
        env=ALEEnvironment(original,"Seaquest",seed)
        try:
            if env.metadata()!=original_meta["environment"]:
                raise ValueError("Illustration environment changed")
            obs=env.reset()
            for step in steps[:d]:
                obs,reward,done,_=env.step(step["action"])
                status=env.status()
                if (observation_hash(obs)!=step["observation_sha256"] or reward!=step["reward"] or done!=step["done"]
                        or any(status[k]!=step[k] for k in ("frames","lives"))):
                    raise ValueError("Illustration replay diverged")
            screen=env.rgb()
            pixel,slots=replay.diver_pixels(screen,int(env.wrapped.ale.getRAM()[62]))
            if pixel!="match":
                continue
            greedy=[policies[a].greedy(obs) for a in meta["settings"]["agents"]]
            if greedy!=point[9:12].tolist():
                raise ValueError("Illustration actions differ from saved diagnostics")
            frame=args.output/"shared-state-frame.png"
            Image.fromarray(screen).save(frame)
            result=dict(episode_id=row["episode_id"],seed=seed,decision=d,observation_sha256=observation_hash(obs),
                displayed_frame="Latest RGB frame; every policy actually receives the identical four-frame processed stack",
                frame_file=str(frame),frame_sha256=h.sha(frame),greedy_actions=dict(zip(meta["settings"]["agents"],greedy)),
                before=steps[d]["seaquest"]["before"],diver_hud_slots=slots,
                selection="Prefer both receiving policies DOWN while seed0 UP; then at least one DOWN. Among candidates use minimum seed,decision with six visible HUD icons and active-looking underwater position. Selected for illustration, not prevalence or a causal test.",
                joint_down_receivers=2 if priority==0 else 1,verified_prefix_decisions=d,
                original_trace_sha256=h.sha(path),replay_validation_sha256=h.sha(args.replay/"run.json"))
            (args.output/"shared-state-example.json").write_text(json.dumps(result,indent=2)+"\n")
            print(json.dumps(result),flush=True)
            return
        finally:
            env.close()
    raise ValueError("No visible qualifying example; do not substitute an unverified illustration")


if __name__=="__main__":
    main()

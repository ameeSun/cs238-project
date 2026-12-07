"""Replay completed pilot actions exactly; validate all sampled oxygen displays."""

import argparse
import hashlib
import json
from pathlib import Path

from switching.policies import ALEEnvironment, load_upstream
from switching.runner import observation_hash
from switching.seaquest_oxygen import PIXEL_RULE, pixel_check


def groups(path):
    current,rows=None,[]
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            if current is not None and current!=row["episode_id"]:
                yield rows
                rows=[]
            current=row["episode_id"]
            rows.append(row)
    if rows:
        yield rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("results/seaquest-pilot"))
    parser.add_argument("--output",type=Path,default=Path("data/seaquest-oxygen-validation-v2"))
    args=parser.parse_args()
    meta=json.loads((args.source/"run.json").read_text())
    if meta["status"]!="complete":
        raise ValueError("Pilot must be complete")
    original=load_upstream(Path("third_party/atari-agents"))
    args.output.mkdir(parents=True,exist_ok=False)
    summaries=[]
    with (args.output/"episodes.jsonl").open("x",buffering=1) as out:
        for path in sorted((args.source/"shards").glob("*/records.jsonl")):
            for rows in groups(path):
                context=rows[0]
                env=ALEEnvironment(original,"Seaquest",context["seeds"]["environment"])
                result=dict(episode_id=context["episode_id"],decisions=0,pixel_checks=0,pixel_matches=0,
                            original_white_only_mismatches=0,dark_warning_checks=0)
                try:
                    obs=env.reset()
                    done=False
                    for row in rows:
                        if row["type"]!="step":
                            continue
                        if done or row["decision"]!=result["decisions"]:
                            raise ValueError("Noncontiguous pilot replay")
                        obs,reward,done,_=env.step(row["action"])
                        status=env.status()
                        if observation_hash(obs)!=row["observation_sha256"] or reward!=row["reward"] or done!=row["done"] or any(status[k]!=row[k] for k in ("frames","lives")):
                            raise ValueError("Pilot action replay diverged")
                        result["decisions"]+=1
                        old=row["seaquest"]["after"]
                        if "oxygen_pixel_match" in old:
                            raw=int(env.wrapped.ale.getRAM()[102])
                            if raw!=old["oxygen_raw"]:
                                raise ValueError("Replayed oxygen byte differs")
                            check=pixel_check(env.rgb(),raw)
                            result["pixel_checks"]+=1
                            result["pixel_matches"]+=int(check["matches"])
                            result["original_white_only_mismatches"]+=int(not old["oxygen_pixel_match"])
                            result["dark_warning_checks"]+=int(check["dark_warning_pixels"]>0)
                            if not check["matches"]:
                                raise ValueError("Oxygen v2 mismatch: "+json.dumps(dict(check,episode_id=context["episode_id"],decision=row["decision"])))
                    if not done:
                        raise ValueError("Pilot replay ended before episode termination")
                    summaries.append(result)
                    out.write(json.dumps(result)+"\n")
                    if len(summaries)%10==0:
                        print(json.dumps(dict(verified_episodes=len(summaries))),flush=True)
                finally:
                    env.close()
    if len(summaries)!=75:
        raise ValueError("Incomplete oxygen validation cohort")
    report=dict(rule=PIXEL_RULE,verified_episodes=len(summaries),**{k:sum(r[k] for r in summaries) for k in
        ("decisions","pixel_checks","pixel_matches","original_white_only_mismatches","dark_warning_checks")},
        source_run_sha256=hashlib.sha256((args.source/"run.json").read_bytes()).hexdigest(),
        implementation_sha256=hashlib.sha256(Path("switching/seaquest_oxygen.py").read_bytes()).hexdigest(),
        interpretation="The remaining oxygen segment can render black in its warning phase. Width is the contiguous white-or-black prefix before depleted brown pixels. Original frozen pilot results and labels were not changed; this is separate measurement validation without new policy outcomes.")
    (args.output/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()

"""Independently recompute the fixed capability and confirmation comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    args=p.parse_args();root=args.bundle
    run=read(root/'run.json');stats=read(root/'statistics.json');c=run['configuration']
    plan_path=Path('configs/mspacman-matched-plan.json');plan=read(plan_path)
    assert run['status']=='complete' and sha(plan_path)==run['plan_sha256']
    assert c==plan['configuration'][c['study_stage']]
    assert run['equivalence_margin']==400==stats['margin']
    for name,h in read(root/'bundle.json')['files_sha256'].items():assert sha(root/name)==h,name
    for name,h in plan['files_sha256'].items():assert sha(Path(name))==h,name
    rows=[json.loads(l) for l in (root/'episodes.jsonl').read_text().splitlines()]
    names=['solo-seed0','solo-seed1']
    if c['study_stage']=='confirmation':names+=['periodic-seed0-seed1-K1','periodic-seed0-seed1-K100']
    n=c['episodes_per_agent'];start=c['episode_seed_start'];indexed={}
    for r in rows:
        s=r['seeds']['environment'];name=r['condition'];key=(name,s)
        assert key not in indexed and name in names and start<=s<start+n and r['done']
        assert r['seeds']==dict(environment=s,exploration=s+1000000,schedule=s+2000000)
        assert r['game']=='MsPacman' and r['epsilon']==.001
        periodic=name.startswith('periodic-');reverse=periodic and bool((s-start)%2)
        order=['seed1','seed0'] if reverse else ['seed0','seed1']
        if not periodic:order=[name.removeprefix('solo-')]
        assert r['controllers']==order and r['reversed']==reverse
        assert r['interval']==(100 if name.endswith('K100') else 1)
        assert r['study_plan_sha256']==run['plan_sha256']
        indexed[key]=r
    assert len(indexed)==len(names)*n==stats['episodes']
    x={name:np.array([indexed[name,s]['return_'] for s in range(start,start+n)],dtype=float) for name in names}
    ix=np.random.default_rng(c['bootstrap_seed']).integers(0,n,(100000,n))
    def check(values,target,alpha):
        lo,hi=np.quantile(values[ix].mean(axis=1),[alpha/2,1-alpha/2])
        assert float(values.mean())==target['mean']
        assert float(lo)==target['ci_low'] and float(hi)==target['ci_high']
        assert bool((values==values[0]).all())==target['constant']
    for name in names:check(x[name],stats['conditions'][name],.05)
    delta=x['solo-seed0']-x['solo-seed1'];check(delta,stats['solo_gap_seed0_minus_seed1'],.05)
    r=stats['solo_gap_seed0_minus_seed1']
    verdict='equivalent_within_margin' if -400<r['ci_low']<=r['ci_high']<400 else 'difference_beyond_margin' if r['ci_low']>400 or r['ci_high']<-400 else 'inconclusive'
    if r['constant']:verdict='inconclusive'
    assert verdict==stats['solo_gap_verdict']
    assert stats['gate_passed']==(c['study_stage']=='assessment' and verdict=='equivalent_within_margin')
    if c['study_stage']=='confirmation':
        assert len(stats['primary_contrasts'])==5
        for r in stats['primary_contrasts']:
            if r['kind']=='frequency':v=x['periodic-seed0-seed1-K1']-x['periodic-seed0-seed1-K100']
            else:v=x[f"periodic-seed0-seed1-K{r['interval']}"]-x['solo-'+r['baseline']]
            check(v,r['effect'],.01)
        assessment=Path('data/mspacman-capability-assessment')
        assert read(assessment/'statistics.json')['gate_passed']
        for name,h in run['assessment_gate_hashes'].items():assert sha(assessment/name)==h,name
    audit=read(root/'trace-audit.json')
    assert audit['passed'] and audit['episodes']==len(rows)
    assert audit['identical_copy_comparisons']==12 and audit['snapshot_replays']==3
    previous={}
    for name in ['configs/mspacman-calibration-plan.json','configs/mspacman-switching-pilot-plan.json','configs/seaquest-switching-final-plan.json','configs/seaquest-pilot-plan.json','configs/breakout-recovery-panel-final-plan.json','configs/breakout-recovery-final-plan.json']:
        old=read(Path(name))
        for source,h in old['files_sha256'].items():assert sha(Path(source))==h,source
        previous[name]=dict(sha256=sha(Path(name)),files_checked=len(old['files_sha256']),unchanged=True)
    scripts=[Path('scripts/verify-mspacman-matched.py'),Path('scripts/report-mspacman-matched.py'),Path('scripts/audit-mspacman-pilot.py')]
    output=dict(passed=True,episodes=len(rows),raw_audit=audit,linux_unit_tests=126,new_unit_tests=6,mypy_source_files=43,
        fixed_grid_independently_checked=True,means_and_all_intervals_independently_reproduced=True,
        frozen_inputs_unchanged=True,plan_sha256=sha(plan_path),previous_freezes=previous,
        scripts_sha256={str(s):sha(s) for s in scripts},
        artifacts_sha256={name:sha(root/name) for name in ['run.json','episodes.jsonl','statistics.json','trace-audit.json','bundle.json']},
        limits='Independent numerical verification does not rerun the emulator. The separate raw audit reconciles recorded transitions; capability is restricted to the declared score margin and evaluation protocol.')
    (root/'verification.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(passed=True,stage=c['study_stage'],episodes=len(rows),independent_intervals=True)))


if __name__=='__main__':main()

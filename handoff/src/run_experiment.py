"""Run the requested standalone trajectories and deterministic continuation branches."""
import datetime
import json
import math
import platform
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import gymnasium as gym
import pandas as pd
import yaml
from agents import Agent
from state_adapter import save, restore, write_snapshot, read_snapshot
from trajectory import transition

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
CFG = yaml.safe_load((ROOT / 'config.yaml').read_text())
RUN_ID = 'pendulum-handoff-v1'


def reason(last):
    return 'terminated+truncated' if last['terminated'] and last['truncated'] else ('terminated' if last['terminated'] else ('truncated' if last['truncated'] else 'incomplete'))


def tag(row, trajectory_id, donor, active, seed, snapshot_id=None, handoff_t=None):
    return dict(run_id=RUN_ID, trajectory_id=trajectory_id, donor_id=donor,
                active_policy_id=active, reset_seed=seed, snapshot_id=snapshot_id,
                handoff_t=handoff_t, **row)


def main():
    started = time.perf_counter(); warnings_list=[]; exception=None
    (OUT / 'snapshots').mkdir(parents=True, exist_ok=True)
    config_text=(ROOT / 'config.yaml').read_text()
    (OUT / 'executed_config.yaml').write_text(config_text)
    freeze = subprocess.run([sys.executable,'-m','pip','freeze'], text=True, capture_output=True)
    (OUT / 'pip_freeze.txt').write_text(freeze.stdout)
    git = subprocess.run(['git','rev-parse','HEAD'], cwd=ROOT, text=True, capture_output=True)
    provenance = {'run_id':RUN_ID, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'platform':platform.platform(), 'python':sys.version, 'git_commit_at_start':git.stdout.strip(),
                  'git_error':git.stderr, 'pip_freeze_stderr':freeze.stderr, 'pip_freeze_exit_code':freeze.returncode,
                  'checkpoint_inventory':'checkpoint_inventory.json', 'device':'cpu',
                  'rng':'Gymnasium reset(seed); deterministic policy, torch CPU threads=1; bootstrap separate',
                  'python_environment_note':'venv uses system site packages; see pip freeze and startup warning'}
    try:
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        agents = {name:Agent(name) for name in CFG['agents']}
        transitions=[]; episodes=[]; snapshots=[]; branches=[]
        for donor in CFG['agents']:
          for seed in CFG['reset_seeds']:
            env=gym.make(CFG['env_id']); obs,_=env.reset(seed=seed)
            trajectory_id=f'episode-{donor}-seed{seed:02d}'
            rows=[]; pending=[]
            for step in range(1,201):
                obs,row=transition(env,agents[donor],obs,step); rows.append(row)
                transitions.append(tag(row,trajectory_id,donor,donor,seed))
                if step in CFG['handoff_steps']:
                    snap=save(env); path=OUT/'snapshots'/f'{trajectory_id}-t{step}.json'
                    write_snapshot(path,snap)
                    pending.append({'donor_id':donor,'reset_seed':seed,'handoff_t':step,
                                    'snapshot_id':snap['snapshot_id'],'path':str(path.relative_to(OUT))})
                if row['terminated'] or row['truncated']: break
            env.close()
            returns=[r['reward'] for r in rows]
            episodes.append(dict(run_id=RUN_ID,trajectory_id=trajectory_id,checkpoint_id=donor,
                                 seed=seed,episode_return=math.fsum(returns),length=len(rows),end_reason=reason(rows[-1])))
            for item in pending:
                k=item['handoff_t']; item['prefix_return']=math.fsum(returns[:k])
                item['original_donor_continuation_return']=math.fsum(returns[k:]); snapshots.append(item)
        print(f'Completed {len(episodes)} episodes and {len(snapshots)} snapshots',flush=True)
        for item in snapshots:
          donor=item['donor_id']; seed=item['reset_seed']; k=item['handoff_t']
          for recipient in CFG['agents']:
            env=gym.make(CFG['env_id']); obs=restore(env,read_snapshot(OUT/item['path']))
            trajectory_id=f'branch-{donor}-seed{seed:02d}-t{k}-to-{recipient}'
            rows=[]
            for step in range(k+1,201):
                obs,row=transition(env,agents[recipient],obs,step); rows.append(row)
                transitions.append(tag(row,trajectory_id,donor,recipient,seed,item['snapshot_id'],k))
                if row['terminated'] or row['truncated']:break
            env.close()
            cont=math.fsum(r['reward'] for r in rows); ref=item['original_donor_continuation_return']
            branches.append(dict(run_id=RUN_ID,trajectory_id=trajectory_id,donor_id=donor,recipient_id=recipient,
                                 reset_seed=seed,snapshot_id=item['snapshot_id'],handoff_t=k,
                                 prefix_return=item['prefix_return'],continuation_return=cont,
                                 continuation_length=len(rows),total_return=item['prefix_return']+cont,
                                 original_donor_continuation_return=ref,paired_difference=cont-ref,
                                 end_reason=reason(rows[-1])))
        pd.DataFrame(transitions).to_parquet(OUT/'transitions.parquet',index=False)
        pd.DataFrame(episodes).to_csv(OUT/'episodes.csv',index=False)
        pd.DataFrame(snapshots).to_csv(OUT/'snapshots.csv',index=False)
        pd.DataFrame(branches).to_csv(OUT/'branches.csv',index=False)
        warnings_list=[f'{w.category.__name__}: {w.message} ({w.filename}:{w.lineno})' for w in caught]
        print(f'Completed {len(branches)} branches and {len(transitions)} transitions',flush=True)
    except Exception:
        exception=traceback.format_exc()
        raise
    finally:
        provenance.update(wall_seconds=time.perf_counter()-started, warnings=warnings_list, exception=exception,
                          completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__': main()

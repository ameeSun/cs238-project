"""Compare uninterrupted trajectories against disk snapshots loaded in a child process."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml
from agents import Agent
from state_adapter import save, restore, write_snapshot, read_snapshot
from trajectory import transition

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / 'config.yaml').read_text())
OUT = ROOT / 'results' / 'fidelity'


def worker():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    agents = {a: Agent(a) for a in CFG['agents']}
    branches = {}
    for item in manifest:
        env = gym.make(CFG['env_id'])
        obs = restore(env, read_snapshot(OUT / item['file']))
        rows = []
        for step in range(item['handoff_t'] + 1, 201):
            obs, row = transition(env, agents[item['agent']], obs, step)
            rows.append(row)
            if row['terminated'] or row['truncated']: break
        env.close()
        branches[item['key']] = rows
    (OUT / 'restored.json').write_text(json.dumps(branches))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    manifest, references = [], {}
    for agent_id in CFG['agents']:
        agent = Agent(agent_id)
        for seed in CFG['fidelity_seeds']:
            env = gym.make(CFG['env_id']); obs, _ = env.reset(seed=seed)
            rows, pending = [], []
            for step in range(1, 201):
                obs, row = transition(env, agent, obs, step); rows.append(row)
                if step in CFG['handoff_steps']:
                    snap = save(env); key = f'{agent_id}-seed{seed}-t{step}'
                    filename = key + '.json'; write_snapshot(OUT / filename, snap)
                    pending.append(dict(key=key, agent=agent_id, seed=seed, handoff_t=step,
                                        snapshot_id=snap['snapshot_id'], file=filename))
                if row['terminated'] or row['truncated']: break
            env.close()
            for item in pending:
                references[item['key']] = rows[item['handoff_t']:]; manifest.append(item)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (OUT / 'uninterrupted.json').write_text(json.dumps(references))
    child = subprocess.run([sys.executable, __file__, '--worker'], text=True, capture_output=True)
    (OUT / 'worker.log').write_text('stdout:\n' + child.stdout + '\nstderr:\n' + child.stderr)
    child.check_returncode()
    restored = json.loads((OUT / 'restored.json').read_text())
    metrics = ['obs_before','obs_after','state_before','state_after','policy_input',
               'policy_action','env_action','reward','terminated','truncated','elapsed_steps']
    comparisons, summary = [], []
    for item in manifest:
        ref, new = references[item['key']], restored[item['key']]
        if len(ref) != len(new): raise RuntimeError(f'Length mismatch for {item["key"]}: {len(ref)} vs {len(new)}')
        results = {m: [] for m in metrics}
        for a, b in zip(ref, new):
            row = dict(key=item['key'], snapshot_id=item['snapshot_id'], step=a['step'],
                       reference_seconds=a['duration_seconds'], restored_seconds=b['duration_seconds'],
                       duration_seconds_difference=b['duration_seconds'] - a['duration_seconds'])
            for metric in metrics:
                left, right = np.asarray(a[metric]), np.asarray(b[metric])
                diff = float(np.max(np.abs(left.astype(float) - right.astype(float))))
                exact = bool(np.array_equal(left, right))
                row[metric+'_exact'] = exact; row[metric+'_max_abs_diff'] = diff
                results[metric].append((exact, diff))
            comparisons.append(row)
        for metric, values in results.items():
            summary.append({**item, 'metric': metric, 'steps': len(values),
                            'exact_equal': all(x[0] for x in values),
                            'max_abs_diff': max(x[1] for x in values)})
    pd.DataFrame(comparisons).to_parquet(OUT / 'per_step.parquet', index=False)
    pd.DataFrame(summary).to_csv(OUT / 'fidelity_table.csv', index=False)
    (OUT / 'timing.json').write_text(json.dumps({'wall_seconds': time.perf_counter()-start}, indent=2))
    bad = [row for row in summary if not row['exact_equal']]
    print(f"Fidelity: {len(manifest)} branches, {len(comparisons)} transitions, {len(bad)} mismatch metric groups")
    if bad: raise RuntimeError('Fidelity mismatch: investigate before experiment')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--worker', action='store_true')
    if parser.parse_args().worker: worker()
    else: main()

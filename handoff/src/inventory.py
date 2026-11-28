"""Fetch pinned model artifacts; any network or hash failure stops the inventory."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    ('sac_a', 'qgallouedec/sac-Pendulum-v1-3420645740', 'c1e97b990bf6145abc5ba9397e2915d30813ff55', 'sac'),
    ('sac_b', 'qgallouedec/sac-Pendulum-v1-1194698695', '823bde609e7386ed8d2726fefb62dde7b9b04706', 'sac'),
    ('sb3_sac', 'sb3/sac-Pendulum-v1', 'b44ee96f93ff2e296156b002a2ca4646e197ba32', 'sac'),
    ('sb3_td3', 'sb3/td3-Pendulum-v1', 'f200e871a887a68eec2265f1c6ff366cfbf40ea8', 'td3'),
    ('sb3_ppo', 'sb3/ppo-Pendulum-v1', 'bd9b4a2525f2440eadd95c26ba1de01b6e0cdc13', 'ppo'),
]


def main():
    rows = []
    manifest = ROOT / 'results' / 'checkpoint_inventory.json'
    previous = {r['id']: r for r in json.loads(manifest.read_text())} if manifest.exists() else {}
    for ident, repo, rev, algo in CANDIDATES:
        target = ROOT / 'checkpoints' / ident
        target.mkdir(parents=True, exist_ok=True)
        files = ['README.md', 'args.yml', 'config.yml', 'env_kwargs.yml', 'results.json',
                 f'{algo}-Pendulum-v1.zip', f'{algo}-Pendulum-v1/system_info.txt',
                 f'{algo}-Pendulum-v1/_stable_baselines3_version']
        hashes = {}
        for name in files:
            url = f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
            print(f'Downloading {url}', flush=True)
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(data).hexdigest()
            expected = previous.get(ident, {}).get('files_sha256', {}).get(name)
            if expected is not None and digest != expected:
                raise ValueError(f'SHA-256 mismatch for {ident}/{name}: {digest} != {expected}')
            path.write_bytes(data)
            hashes[name] = digest
        with zipfile.ZipFile(target / f'{algo}-Pendulum-v1.zip') as archive:
            model_data = json.loads(archive.read('data'))
            policy_hash = hashlib.sha256(archive.read('policy.pth')).hexdigest()
        text_args = (target / 'args.yml').read_text()
        import re
        match = re.search(r'  - - seed\n    - ([^\n]+)', text_args)
        args_seed = match.group(1) if match else 'unknown'
        rows.append({'id': ident, 'repo_url': 'https://huggingface.co/' + repo,
                     'revision': rev, 'algorithm': algo.upper(), 'env_id': 'Pendulum-v1',
                     'files_sha256': hashes, 'policy_pth_sha256': policy_hash,
                     'training_seed_in_args': args_seed, 'seed_in_saved_model': model_data.get('seed', 'unknown'),
                     'saved_num_timesteps': model_data.get('num_timesteps', 'unknown'),
                     'training_budget': '100000' if algo == 'ppo' else '20000',
                     'policy': 'MlpPolicy', 'actor_architecture': {'sac': 'MLP 3-256-256, ReLU; SAC actor heads', 'td3': 'MLP 3-400-300, from model card', 'ppo': 'unknown'}[algo], 'policy_kwargs': str(model_data.get('policy_kwargs', 'unknown')),
                     'training_wrappers': 'unknown; RL Zoo dummy vector environment noted in args',
                     'normalization': 'model card says normalize=False; no saved VecNormalize statistics',
                     'action_scaling': 'SB3 policy output rescaled to action-space bounds [-2, 2]; Pendulum clips to [-2, 2]',
                     'training_system_info': (target / f'{algo}-Pendulum-v1/system_info.txt').read_text(),
                     'missing_metadata': ['complete training wrapper stack', 'evaluation seed set'],
                     'seed_discrepancy': 'args seed and saved model seed disagree' if args_seed != str(model_data.get('seed')) else 'none known'})
    (ROOT / 'results' / 'checkpoint_inventory.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()

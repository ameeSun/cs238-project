import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from switching.frequency import make_grid
from switching.runner import EvaluationRunner, JsonlSink
from switching.serve_frequency import Binding, RULE, ServingEnvironment, ServingPolicy, ServingSink, audit_serves
from switching.study import file_hash


class FakeWrapped:
    actions = {0:0, 1:1, 2:3, 3:4}

    def __init__(self):
        self.ale = self
        self.t = 0
        self.history = [0] * 4

    def reset(self):
        self.t = 0
        self.history = [0] * 4
        return self.history[:]

    def getRAM(self):
        ram = [0] * 128
        ram[101] = 0 if self.t in (0,3) else 100
        return ram

    def step(self, action):
        self.t += 1
        self.history = self.history[1:] + [action]
        return self.history[:], 2, self.game_over(), {}

    def getEpisodeFrameNumber(self):
        return self.t * 4

    def game_over(self):
        return self.t == 12

    def lives(self):
        return 5

    def close(self):
        pass


class FakeEnvironment(ServingEnvironment):
    def _make_environment(self):
        return FakeWrapped()


class Policy:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def act(self, obs, epsilon):
        self.calls += 1
        return self.action

    def greedy(self, obs):
        return self.action


class ServingFrequencyTests(unittest.TestCase):
    def build(self, root):
        exp = make_grid('Breakout',['seed0','seed2'],{'seed0':'seed0-copy','seed2':'seed2-copy'},'pilot',69000,2)
        hashes = {'seed0':'A','seed0-copy':'A','seed2':'B','seed2-copy':'B'}
        environment = {'game':'Fixture'}
        env_hash = hashlib.sha256(json.dumps(environment,sort_keys=True).encode()).hexdigest()
        weights_hash = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        binding = Binding()
        def factory(seed):
            binding.environment = FakeEnvironment(None,'Fixture',seed)
            return binding.environment
        policies = {name:ServingPolicy(Policy(2 if sha=='A' else 3),binding) for name,sha in hashes.items()}
        sink = JsonlSink(root/'records.jsonl',metadata=dict(checkpoint_hashes=hashes,
            environment_sha256=env_hash,checkpoint_set_sha256=weights_hash))
        try:
            EvaluationRunner(factory,policies,ServingSink(sink,binding)).run(exp)
        finally:
            sink.close()
        manifest = dict(status='complete',configuration=asdict(exp),configuration_sha256=exp.digest(),serve_rule=RULE,
            records_sha256=file_hash(root/'records.jsonl'),checkpoint_hashes=hashes,environment=environment,
            environment_sha256=env_hash,checkpoint_set_sha256=weights_hash)
        (root/'run.json').write_text(json.dumps(manifest))
        return manifest

    def test_real_runner_preserves_history_rewards_timing_and_self_switches(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            self.build(root)
            manifest,episodes=audit_serves(root)
            self.assertEqual(manifest['fullgame_audit']['exact_copy_episodes'],8)
            self.assertEqual(manifest['serve_audit']['forced_decisions'],56)
            self.assertEqual(len(episodes),28)
            self.assertTrue(all(r['return_']==24 and r['decisions']==12 and r['frames']==48 for r in episodes))
            rows=[json.loads(x) for x in (root/'records.jsonl').read_text().splitlines()]
            steps=[r for r in rows if r['type']=='step' and r['episode_id']=='periodic-1:69000:0']
            self.assertEqual([r['controller'] for r in steps[:4]],['seed0','seed2','seed0','seed2'])
            self.assertTrue(steps[0]['forced_serve'] and steps[3]['forced_serve'])
            self.assertEqual(steps[3]['decision'],3)
            self.assertFalse(steps[3]['policy_queried'])
            self.assertEqual(steps[3]['frames'],16)

    def test_serve_audit_rejects_incorrect_rule_flags_after_rehash(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            manifest=self.build(root)
            rows=[json.loads(x) for x in (root/'records.jsonl').read_text().splitlines()]
            next(r for r in rows if r['type']=='step')['forced_serve']=False
            (root/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            manifest['records_sha256']=file_hash(root/'records.jsonl')
            (root/'run.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'serving'):
                audit_serves(root)

    def test_forced_actions_do_not_query_model_and_one_step_retains_stack(self):
        binding=Binding()
        binding.environment=FakeEnvironment(None,'Fixture',1)
        obs=binding.environment.reset()
        policy=Policy(2)
        wrapped=ServingPolicy(policy,binding)
        self.assertEqual(wrapped.act(obs,.001),1)
        self.assertEqual(policy.calls,0)
        obs,_,_,_=binding.environment.step(1)
        self.assertEqual(obs,[0,0,0,1])
        self.assertEqual(wrapped.act(obs,.001),2)
        self.assertEqual(policy.calls,1)

import unittest

from switching.launch_study import classify_context, normalize_launch
from switching.launch_analysis import launch_statistics


def frame(x=0, y=0, reward=0, lives=5):
    return dict(ball=dict(ram_x=x, ram_y=y, absent=y == 0, present=0 < y <= 187), reward=reward, lives=lives)


class LaunchStudyTests(unittest.TestCase):
    def test_classifier_distinguishes_absence_motion_reward_and_transitions(self) -> None:
        self.assertEqual(classify_context([frame()] * 30), "waiting_launch")
        self.assertIsNone(classify_context([frame()] * 29))
        self.assertIsNone(classify_context([frame(100, 100)] * 30))
        moving = [frame(i, 100) for i in range(30)]
        self.assertEqual(classify_context(moving), "active_no_recent_reward")
        moving[20] = frame(20, 100, reward=1)
        self.assertEqual(classify_context(moving), "active_recent_reward")
        moving[20] = frame(20, 100)
        moving[19] = frame(19, 100, reward=1)
        self.assertEqual(classify_context(moving), "active_no_recent_reward")
        self.assertIsNone(classify_context(moving[:-1] + [frame()]))
        self.assertIsNone(classify_context([frame()] * 29 + [frame(lives=4)]))
        self.assertIsNone(classify_context([frame(y=190)] * 30))

    def test_common_launch_requires_actual_ball_motion_and_retains_actions(self) -> None:
        class Fake:
            seed = 1
            def __init__(self, launch=True):
                self.launch = launch
                self.actions = []
                self.wrapped = type("Wrapper", (), {"ale": self})()
            def getRAM(self):
                ram = [0] * 128
                if self.actions and self.launch:
                    ram[99], ram[101] = len(self.actions), 100
                return ram
            def status(self):
                return {"lives": 5}
            def step(self, action):
                self.actions.append(action)
                return len(self.actions), 0, False, {}
        env = Fake()
        _, actions, reward = normalize_launch(env, None, 8)
        self.assertEqual(actions, [1, 1])
        self.assertEqual(env.actions, actions)
        self.assertEqual(reward, 0)
        with self.assertRaisesRegex(RuntimeError, "do not silently discard"):
            normalize_launch(Fake(False), None, 8)

    def test_attenuation_keeps_natural_and_launched_effects_paired(self) -> None:
        bank, pairs = [], []
        for source, target in (("seed0", "seed2"), ("seed2", "seed0")):
            for category in ("waiting_launch", "active_no_recent_reward", "active_recent_reward"):
                for index in range(4):
                    identity = f"{source}-{category}-{index}"
                    bank.append(dict(case_id=identity, source=source, target=target, source_episode=identity,
                                     eligible=True, context=category))
                    for stage in (("natural", "standardized_launch") if category == "waiting_launch" else ("natural",)):
                        delta = (40 if stage == "natural" else 5) + index * 10
                        pairs.append(dict(case_id=identity, source=source, target=target, category=category,
                            stage=stage, delta=delta, continue_return=100, handoff_return=100 + delta))
        settings = dict(alpha=.05, bootstrap_seed=2026, bootstrap_repetitions=200, minimum_category_episodes=10)
        result = launch_statistics(pairs, bank, settings)
        self.assertEqual(result["family_size"], 10)
        for row in result["summary"]:
            if row["stage"] == "attenuation":
                self.assertEqual((row["mean_delta"], row["family_ci_low"], row["family_ci_high"]), (35, 35, 35))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            launch_statistics(pairs + pairs[:1], bank, settings)
        with self.assertRaisesRegex(ValueError, "Missing"):
            launch_statistics(pairs[1:], bank, settings)
        sparse_bank = [r for r in bank if not (r["source"] == "seed2" and r["context"] == "waiting_launch")]
        sparse_pairs = [r for r in pairs if r["case_id"] in {b["case_id"] for b in sparse_bank}]
        sparse = launch_statistics(sparse_pairs, sparse_bank, settings)
        self.assertEqual(len(sparse["summary"]), 10)
        for row in sparse["summary"]:
            if row["source"] == "seed2" and row["category"] == "waiting_launch":
                self.assertEqual(row["episodes"], 0)
                self.assertIsNone(row["family_ci_low"])


if __name__ == "__main__":
    unittest.main()

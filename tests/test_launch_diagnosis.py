import types
import unittest
from unittest.mock import patch

from switching.launch_diagnosis import continuation


class ProbeEnvironment:
    def __init__(self):
        self.ram = [0] * 128
        self.wrapped = types.SimpleNamespace(ale=types.SimpleNamespace(getRAM=lambda: self.ram))
        self.decisions = 0

    def step(self, action):
        self.decisions += 1
        if action == 1:
            self.ram[101] = 30
        return [int(self.ram[101] > 0)], 5 if self.decisions == 3 else 0, self.decisions == 3, {}

    def status(self):
        return dict(frames=4 * self.decisions, lives=5)


class DiagnosisTests(unittest.TestCase):
    @patch("switching.launch_diagnosis.preference", return_value={"greedy": 2})
    def test_wall_loop_is_not_misreported_as_a_launch(self, _):
        env = ProbeEnvironment()
        policy = types.SimpleNamespace(greedy=lambda obs: 2)
        result = continuation(env, [0], policy, 2)
        self.assertEqual(result["observation_count"], 1)
        self.assertIsNone(result["first_fire"])
        self.assertIsNone(result["first_ball"])
        self.assertIsNone(result["first_reward"])
        self.assertEqual(result["actions"], [2, 2])

    @patch("switching.launch_diagnosis.preference", return_value={"greedy": 2})
    def test_first_event_timing_and_termination(self, _):
        env = ProbeEnvironment()
        actions = iter([2, 1, 2])
        result = continuation(env, [0], types.SimpleNamespace(greedy=lambda obs: next(actions)), 100)
        self.assertEqual(result["first_fire"], 2)
        self.assertEqual(result["first_ball"], 2)
        self.assertEqual(result["first_reward"], 3)
        self.assertEqual(result["return_"], 5)
        self.assertEqual(len(result["actions"]), 3)
        self.assertEqual(result["observation_count"], 2)

import copy
import json
from pathlib import Path
import unittest

import numpy as np

from switching.seaquest_pilot import FeatureSink, features, oxygen_context, screening, statistics


class SeaquestPilotTests(unittest.TestCase):
    def test_oxygen_boundaries_exclude_reset_surface_and_crash(self):
        self.assertEqual(oxygen_context(0,100,0),"unclassified")
        self.assertEqual(oxygen_context(1,100,0),"low")
        self.assertEqual(oxygen_context(16,100,0),"low")
        self.assertEqual(oxygen_context(17,100,0),"normal")
        self.assertEqual(oxygen_context(64,100,0),"normal")
        self.assertEqual(oxygen_context(65,100,0),"unclassified")
        self.assertEqual(oxygen_context(8,46,0),"unclassified")
        self.assertEqual(oxygen_context(8,100,1),"unclassified")

    def test_full_oxygen_ram64_has_a_63_pixel_bar(self):
        class Env:
            def __init__(self):
                self.wrapped=type("Wrapper",(),dict(ale=self))()

            def getRAM(self):
                ram=np.zeros(128,dtype=np.uint8)
                ram[102],ram[97],ram[70]=64,67,76
                return ram

            def rgb(self):
                screen=np.zeros((210,160,3),dtype=np.uint8)
                screen[172,49:112]=[214,214,214]
                return screen
        value=features(Env(),True)
        self.assertEqual(value["oxygen_context"],"normal")
        self.assertEqual(value["oxygen_white_pixels"],63)
        self.assertTrue(value["oxygen_pixel_match"])

    def test_copy_digest_ignores_controller_name_but_detects_action_change(self):
        class Downstream:
            def emit(self,row):
                pass
        env=type("Env",(),dict(last_features=dict(before=dict(oxygen_raw=20),after=dict(oxygen_raw=19))))()
        sink=FeatureSink(Downstream(),dict(env=env))
        row=dict(type="step",controller="seed0",decision=0,action=13,reward=20,lives=4,frames=4,
                 done=False,observation_sha256="hash")
        sink.emit(row)
        baseline=sink.digest.hexdigest()
        sink.reset_digest()
        sink.emit(dict(row,controller="seed0-copy"))
        self.assertEqual(sink.digest.hexdigest(),baseline)
        sink.reset_digest()
        sink.emit(dict(row,action=10))
        self.assertNotEqual(sink.digest.hexdigest(),baseline)

    def fixtures(self):
        config=json.loads(Path("configs/seaquest-pilot.json").read_text())
        config["bootstrap_repetitions"]=100
        rows=[]
        for agent in config["agents"]:
            for i in range(25):
                rows.append(dict(controller=agent,seeds=dict(environment=150000+i),return_=1000+i,
                    decisions=1200,frames=4800,elapsed_seconds=2,
                    diagnostics=dict(oxygen_pixel_checks=48,oxygen_pixel_matches=48,low_oxygen_decisions=200,
                        normal_oxygen_decisions=900,unclassified_decisions=100,first_positive_reward_decision=20)))
        return rows,config

    def test_operational_screen_requires_reward_and_handoff_eligibility(self):
        rows,config=self.fixtures()
        values=rows[:25]
        self.assertTrue(screening(values,config)["usable"])
        bad=copy.deepcopy(values)
        for r in bad[:6]:
            r["decisions"]=900
        self.assertFalse(screening(bad,config)["usable"])
        for r in bad:
            r["return_"]=500
        self.assertFalse(screening(bad,config)["usable"])

    def test_statistics_validate_complete_grid_and_bootstrap_reproducibly(self):
        rows,config=self.fixtures()
        result=statistics(rows,config)
        self.assertEqual(result,statistics(rows,config))
        self.assertEqual(result["episodes"],75)
        self.assertEqual(len(result["candidate_pairs"]),3)
        self.assertEqual(result["agents"]["seed1"]["mean_return"],1012)
        bad=copy.deepcopy(rows)
        bad[-1]=copy.deepcopy(bad[-2])
        with self.assertRaises(ValueError):
            statistics(bad,config)


if __name__ == "__main__":
    unittest.main()

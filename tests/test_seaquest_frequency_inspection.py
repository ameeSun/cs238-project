import importlib.util
from pathlib import Path
import unittest

import numpy as np


def script(name):
    spec=importlib.util.spec_from_file_location(name,Path("scripts")/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


inspect=script("inspect-seaquest-frequency")
replay=script("replay-seaquest-frequency")


class SeaquestInspectionTests(unittest.TestCase):
    def test_action_axes_distinguish_opposition_from_fire(self):
        self.assertEqual(len(inspect.ACTIONS),18)
        self.assertEqual(inspect.ACTIONS[2],(0,-1,0))
        self.assertEqual(inspect.ACTIONS[5],(0,1,0))
        self.assertEqual(inspect.ACTIONS[14],(1,-1,1))
        self.assertEqual(inspect.ACTIONS[17],(-1,1,1))
        self.assertEqual(inspect.ACTIONS[1],(0,0,1))

    def test_six_blink_is_ambiguous_instead_of_validated(self):
        frame=np.zeros((210,160,3),dtype=np.uint8)
        self.assertEqual(replay.diver_pixels(frame,6)[0],"six_blink_ambiguous")
        self.assertEqual(replay.diver_pixels(frame,0)[0],"match")
        for i in range(3):
            frame[180,60+8*i]=[24,26,167]
        self.assertEqual(replay.diver_pixels(frame,3)[0],"match")
        self.assertEqual(replay.diver_pixels(frame,6)[0],"mismatch")
        self.assertEqual(replay.diver_pixels(frame,0)[0],"mismatch")

    def test_life_loss_teleport_is_not_a_surface_return(self):
        def feature(y,divers):
            return dict(x=70,y=y,collected_divers_raw=divers,crash=0,oxygen_raw=12,oxygen_context="low")
        steps=[dict(type="step",decision=0,action=2,reward=10.,lives=4,
                    seaquest=dict(before=feature(101,6),after=feature(100,6))),
               dict(type="step",decision=1,action=2,reward=10.,lives=3,
                    seaquest=dict(before=feature(100,6),after=feature(46,0)))]
        for row in steps:
            row.update(episode_id="test",condition="solo-seed0",controller="seed0",controllers=["seed0"],seeds=dict(environment=10))
        result=inspect.summarize(steps+[dict(type="episode",return_=20)],dict(surface_y_proxy=46,near_surface_y_proxy=50,maximum_contiguous_motion_pixels=16))
        self.assertEqual(result["counts"].get("surface_entry_proxy",0),0)
        self.assertEqual(result["counts"].get("six_to_lower_near_surface_proxy",0),0)
        self.assertEqual(result["life_events"][0]["loss"],1)
        self.assertEqual(result["life_events"][0]["decisions"],2)
        self.assertEqual(result["life_events"][0]["reward"],20)

    def fixture(self):
        config=dict(agents=["seed0","seed1","seed2"],intervals=[1,100],environment_seed_start=10,
                    environment_seed_blocks=4,bootstrap_seed=12,bootstrap_repetitions=200)
        rows=[]
        for name in inspect.conditions(config):
            for i in range(4):
                periodic=name.startswith("periodic")
                slow=name.endswith("K100")
                controllers=name.split("-")[1:3] if periodic else [name.split("-")[1]]
                if periodic and i%2:
                    controllers=list(reversed(controllers))
                rows.append(dict(condition=name,seed=10+i,controllers=controllers,return_=100+i+(10 if slow else 0),
                    counts=dict(decisions=200 if slow else 100,positive_reward_decisions=10),depth={},diver_load={}))
        return rows,config

    def test_shared_seed_bootstrap_and_rate_identity(self):
        rows,c=self.fixture()
        stats=inspect.statistics(rows,c)
        for r in stats["direct_comparisons"]:
            self.assertEqual(r["family_ci"],[10.,10.])
            self.assertAlmostEqual(r["duration_component"]+r["rate_component"],10.)

    def test_incomplete_or_differently_started_pairs_rejected(self):
        rows,c=self.fixture()
        with self.assertRaises(ValueError):
            inspect.statistics(rows[:-1],c)
        row=next(r for r in rows if r["condition"]=="periodic-seed0-seed1-K100")
        row["controllers"]=list(reversed(row["controllers"]))
        with self.assertRaises(ValueError):
            inspect.statistics(rows,c)


if __name__=="__main__":
    unittest.main()

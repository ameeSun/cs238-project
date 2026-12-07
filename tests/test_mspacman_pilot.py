import copy
import json
from pathlib import Path
import unittest

from switching.mspacman_pilot import direction, jobs, PilotSink, statistics


class MsPacmanPilotTests(unittest.TestCase):
    def config(self, stage="switching"):
        name="mspacman-calibration" if stage=="calibration" else "mspacman-switching-pilot"
        c=json.loads(Path("configs",name+".json").read_text())
        c["bootstrap_repetitions"]=200
        return c

    def rows(self, c):
        result=[]
        for j in jobs(c):
            score=2000+200*int(j["agents"][0][-1])+(j["seed"]-c["episode_seed_start"])
            if j["kind"]=="periodic":score+=50 if j["interval"]==1 else -50
            result.append(dict(condition=j["name"],game="MsPacman",epsilon=.001,return_=float(score),
                controllers=list(reversed(j["agents"])) if j["reverse"] else j["agents"],reversed=j["reverse"],
                interval=j["interval"],seeds=dict(environment=j["seed"],exploration=j["seed"]+1000000,schedule=j["seed"]+2000000),
                decisions=1000,frames=4000,done=True,handoffs=10 if j["kind"]=="periodic" else 0))
        return result

    def test_fixed_counts_and_matched_balanced_initial_agents(self):
        self.assertEqual(len(jobs(self.config("calibration"))),75)
        c=self.config();all_jobs=jobs(c)
        self.assertEqual(len(all_jobs),180)
        for pair in (("seed0","seed1"),("seed0","seed2"),("seed1","seed2")):
            one=[j for j in all_jobs if j["agents"]==list(pair) and j["interval"]==1]
            hundred=[j for j in all_jobs if j["agents"]==list(pair) and j["interval"]==100]
            self.assertEqual(sum(j["reverse"] for j in one),10)
            self.assertEqual([j["reverse"] for j in one],[j["reverse"] for j in hundred])
        self.assertEqual(jobs(c,5,10),[j for j in all_jobs if 241005<=j["seed"]<241010])

    def test_two_passing_agents_make_one_pair_not_three(self):
        c=self.config();c["agents"]=["seed0","seed2"]
        self.assertEqual(len(jobs(c)),80)
        self.assertEqual(len(statistics(self.rows(c),c)["direct_comparisons"]),1)

    def test_policy_indices_are_mapped_through_ale_codes(self):
        mapping={"0":0,"1":2,"2":3,"3":4,"4":5,"5":6,"6":7,"7":8,"8":9}
        self.assertEqual(direction(1,mapping),(0,-1))
        self.assertEqual(direction(4,mapping),(0,1))
        self.assertEqual(direction(5,mapping),(1,-1))
        self.assertNotEqual(direction(4,mapping),(-1,0))

    def test_direct_contrast_keeps_common_seed_noise_paired(self):
        c=self.config();report=statistics(self.rows(c),c)
        self.assertEqual(len(report["direct_comparisons"]),3)
        self.assertEqual(len(report["secondary_solo_comparisons"]),12)
        for r in report["direct_comparisons"]:
            self.assertEqual(r["k1_minus_k100"]["mean"],100.)
            self.assertEqual(r["k1_minus_k100"]["ci_low"],100.)
            self.assertEqual(r["k1_minus_k100"]["ci_high"],100.)

    def test_missing_duplicate_misassigned_and_wrong_rng_rejected(self):
        c=self.config();rows=self.rows(c)
        for bad in (rows[:-1],rows+rows[:1]):
            with self.assertRaises(ValueError):statistics(bad,c)
        bad=copy.deepcopy(rows);bad[-1]["reversed"]=not bad[-1]["reversed"]
        with self.assertRaises(ValueError):statistics(bad,c)
        bad=copy.deepcopy(rows);bad[0]["seeds"]["exploration"]+=1
        with self.assertRaises(ValueError):statistics(bad,c)

    def test_screen_is_readiness_not_score_equivalence(self):
        c=self.config("calibration");rows=self.rows(c)
        self.assertEqual(statistics(rows,c)["ready_agents"],["seed0","seed1","seed2"])
        for r in rows:
            if r["controllers"]==["seed0"]:r["return_"]=999
            if r["controllers"]==["seed1"] and r["seeds"]["environment"]<240006:r["return_"]=0
            if r["controllers"]==["seed2"] and r["seeds"]["environment"]<240006:r["decisions"]=249
        self.assertEqual(statistics(rows,c)["ready_agents"],[])

    def test_copy_digest_ignores_controller_names_but_detects_action_change(self):
        class Sink:
            def emit(self,row):pass
        sink=PilotSink(Sink())
        base=dict(type="step",decision=0,action=1,reward=20.,lives=3,frames=4,done=False,observation_sha256="x",controller="seed0")
        sink.emit(base);original=sink.digest.hexdigest()
        sink.reset_digest();sink.emit(dict(base,controller="seed0-copy"))
        self.assertEqual(sink.digest.hexdigest(),original)
        sink.reset_digest();sink.emit(dict(base,action=2))
        self.assertNotEqual(sink.digest.hexdigest(),original)


if __name__=="__main__":unittest.main()

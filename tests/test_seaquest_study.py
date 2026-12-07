import copy
import json
from pathlib import Path
import random
import unittest

import numpy as np

from switching.seaquest_study import full_jobs, rng_hash, tasks
from switching.seaquest_study_analysis import full_statistics, paired_statistics
from switching.snapshots import capture_randomness, restore_randomness, seed_external


class SeaquestStudyTests(unittest.TestCase):
    def config(self):
        c=json.loads(Path("configs/seaquest-switching-final.json").read_text())
        c["bootstrap_repetitions"]=100
        return c

    def full_rows(self):
        c=self.config()
        values={a:100+20*i for i,a in enumerate(c["agents"])}
        rows=[]
        for j in full_jobs(c):
            score=sum(values[a] for a in j["agents"])/len(j["agents"])+(5 if j["kind"]=="periodic" else 0)+(j["seed"]-160000)
            rows.append(dict(condition=j["name"],seeds=dict(environment=j["seed"]),
                controllers=list(reversed(j["agents"])) if j["reverse"] else j["agents"],reversed=j["reverse"],
                interval=j["interval"],game="Seaquest",epsilon=.001,done=True,return_=score,handoffs=int(j["kind"]=="periodic")))
        return rows,c

    def test_full_grid_is_1500_and_starters_are_balanced(self):
        jobs=full_jobs(self.config())
        self.assertEqual(len(jobs),1500)
        self.assertEqual(len({(j["name"],j["seed"]) for j in jobs}),1500)
        for name in {j["name"] for j in jobs if j["kind"]=="periodic"}:
            chosen=[j for j in jobs if j["name"]==name]
            self.assertEqual(len(chosen),100)
            self.assertEqual(sum(j["reverse"] for j in chosen),50)
        self.assertEqual(full_jobs(self.config(),5,10),[j for j in jobs if 160005<=j["seed"]<160010])

    def test_shards_cover_each_planned_source_and_seed_exactly(self):
        work=tasks(self.config())
        full=[i for t in work if t["kind"]=="full" for i in range(t["begin"],t["end"])]
        self.assertEqual(sorted(full),list(range(100)))
        for source in self.config()["agents"]:
            indices=[i for t in work if t["kind"]=="paired" and t["source"]==source for i in range(t["begin"],t["end"])]
            self.assertEqual(sorted(indices),list(range(100)))

    def test_full_seed_noise_cancels_in_all_36_paired_contrasts(self):
        rows,c=self.full_rows()
        report=full_statistics(rows,c)
        self.assertEqual(len(report["comparisons"]),36)
        mean=[r for r in report["comparisons"] if r["baseline"]=="solo_mean_descriptive"]
        self.assertEqual(len(mean),12)
        self.assertTrue(all(r["mean_delta"]==r["family_ci_low"]==r["family_ci_high"]==5 for r in mean))

    def test_incomplete_or_misoriented_full_game_grid_rejected(self):
        rows,c=self.full_rows()
        with self.assertRaises(ValueError):
            full_statistics(rows[:-1],c)
        bad=copy.deepcopy(rows)
        bad[-1]["reversed"]=not bad[-1]["reversed"]
        with self.assertRaises(ValueError):
            full_statistics(bad,c)

    def paired_rows(self):
        c=self.config()
        bank,rows=[],[]
        for i,source in enumerate(c["agents"]):
            for n in range(100):
                row=dict(source=source,episode_id=f"paired-{source}-{n}",source_episode=f"{source}:{n}",
                    seeds=dict(environment=c["paired_seed_bases"][source]+n),eligible=n<(90,100,80)[i],
                    oxygen_context=("low","normal","unclassified")[n%3])
                bank.append(row)
                if row["eligible"]:
                    outcomes={a:dict(return_=500+n+20*j) for j,a in enumerate(c["agents"])}
                    rows.append(dict(row,outcomes=outcomes))
        return rows,bank,c

    def test_direction_sign_eligibility_and_oxygen_conditioning(self):
        rows,bank,c=self.paired_rows()
        report=paired_statistics(rows,bank,c)
        self.assertEqual(len(report["directions"]),6)
        self.assertEqual(report["eligibility"]["seed0"]["eligible"],90)
        forward=next(r for r in report["directions"] if (r["source"],r["receiver"])==("seed0","seed2"))
        backward=next(r for r in report["directions"] if (r["source"],r["receiver"])==("seed2","seed0"))
        self.assertEqual(forward["primary"]["mean"],40)
        self.assertEqual(backward["primary"]["mean"],-40)
        self.assertEqual(forward["low_minus_normal"]["mean"],0)
        self.assertEqual(report["return_matrix"]["seed0"]["seed1"]["episodes"],90)

    def test_missing_paired_branches_and_wrong_delta_index_rejected(self):
        rows,bank,c=self.paired_rows()
        bad=copy.deepcopy(rows)
        del bad[0]["outcomes"]["seed1"]
        with self.assertRaises(ValueError):
            paired_statistics(bad,bank,c)
        with self.assertRaises(ValueError):
            paired_statistics(rows+rows[:1],bank,c)

    def test_rng_fingerprint_restores_all_loaded_generators(self):
        original=capture_randomness()
        try:
            seed_external(2026)
            state=capture_randomness()
            reference=rng_hash()
            random.random()
            np.random.random()
            self.assertNotEqual(rng_hash(),reference)
            restore_randomness(state)
            self.assertEqual(rng_hash(),reference)
        finally:
            restore_randomness(original)


if __name__=="__main__":
    unittest.main()

import copy
import json
from pathlib import Path
import tempfile
import unittest

from switching.mspacman_matched import configurations, gate, statistics, validate_grid
from switching.mspacman_pilot import jobs


class MatchedMsPacmanTests(unittest.TestCase):
    def config(self, stage="assessment"):
        c=configurations()[stage]
        c.update(episodes_per_agent=20,bootstrap_repetitions=1000)
        return c

    def rows(self,c):
        result=[]
        for j in jobs(c):
            i=j['seed']-c['episode_seed_start']
            score=4000+100*i
            if j['name']=='solo-seed1':score+=100+(-1 if i%2 else 1)*20
            elif j['kind']=='periodic':score-=1000 if j['interval']==1 else 500
            result.append(dict(condition=j['name'],game='MsPacman',epsilon=.001,return_=float(score),
                controllers=list(reversed(j['agents'])) if j['reverse'] else j['agents'],reversed=j['reverse'],
                interval=j['interval'],seeds=dict(environment=j['seed'],exploration=j['seed']+1000000,schedule=j['seed']+2000000),
                decisions=1000,frames=4000,done=True,handoffs=10 if j['kind']=='periodic' else 0))
        return result

    def test_fixed_disjoint_cohorts_and_balanced_matched_starts(self):
        configs=configurations();a=configs['assessment'];f=configs['confirmation']
        self.assertEqual(len(jobs(a)),600);self.assertEqual(len(jobs(f)),400)
        self.assertTrue(set(j['seed'] for j in jobs(a)).isdisjoint(j['seed'] for j in jobs(f)))
        one=[j for j in jobs(f) if j['kind']=='periodic' and j['interval']==1]
        hundred=[j for j in jobs(f) if j['kind']=='periodic' and j['interval']==100]
        self.assertEqual(sum(j['reverse'] for j in one),50)
        self.assertEqual([j['reverse'] for j in one],[j['reverse'] for j in hundred])

    def test_paired_noise_cancels_and_equivalence_requires_interval(self):
        c=self.config();rows=self.rows(c);s=statistics(rows,c,400)
        self.assertTrue(s['gate_passed']);self.assertAlmostEqual(s['solo_gap_seed0_minus_seed1']['mean'],-100)
        for r in rows:
            if r['condition']=='solo-seed1':r['return_']+=6000*(-1 if r['seeds']['environment']%2 else 1)
        s=statistics(rows,c,400)
        self.assertAlmostEqual(s['solo_gap_seed0_minus_seed1']['mean'],-100)
        self.assertFalse(s['gate_passed'])

    def test_constant_or_boundary_difference_does_not_establish_equivalence(self):
        c=self.config();rows=self.rows(c)
        for r in rows:
            if r['condition']=='solo-seed1':r['return_']=4000+100*(r['seeds']['environment']-c['episode_seed_start'])+400
        s=statistics(rows,c,400)
        self.assertFalse(s['gate_passed']);self.assertTrue(s['solo_gap_seed0_minus_seed1']['constant'])

    def test_all_five_confirmation_contrasts_have_correct_sign_and_pairing(self):
        c=self.config('confirmation');s=statistics(self.rows(c),c,400)
        self.assertFalse(s['gate_passed']);self.assertEqual(s['family_size'],5)
        effects={r['name']:r['effect'] for r in s['primary_contrasts']}
        self.assertEqual(effects['K1-minus-K100']['mean'],-500)
        self.assertEqual(effects['K1-minus-K100']['ci_high'],-500)
        self.assertEqual(effects['K1-minus-seed0']['mean'],-1000)
        self.assertEqual(effects['K100-minus-seed1']['mean'],-600)

    def test_invalid_grids_rejected(self):
        c=self.config();rows=self.rows(c)
        for bad in (rows[:-1],rows+rows[:1]):
            with self.assertRaises(ValueError):validate_grid(bad,c)
        for field,value in [('done',False),('return_',float('nan')),('controllers',['seed2'])]:
            bad=copy.deepcopy(rows);bad[0][field]=value
            with self.assertRaises(ValueError):validate_grid(bad,c)
        bad=copy.deepcopy(rows);bad[0]['seeds']['exploration']+=1
        with self.assertRaises(ValueError):validate_grid(bad,c)

    def test_gate_rejects_unrelated_or_incomplete_assessment(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            (p/'run.json').write_text(json.dumps(dict(status='failed')))
            with self.assertRaises(ValueError):gate(p,'study')
            (p/'run.json').write_text(json.dumps(dict(status='complete',output_sha256={},plan_sha256='other',configuration={'study_stage':'assessment'})))
            with self.assertRaises(ValueError):gate(p,'study')


if __name__=='__main__':unittest.main()

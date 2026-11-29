import json
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from switching.config import Checkpoint
from switching.staged_study import cohort_status, main, phase2_design


class StagedDesignTests(unittest.TestCase):
    def fixture(self):
        entries={f'p{i}':Checkpoint(f'p{i}','Breakout',i,'unused',f'hash{i}','fixture') for i in range(5)}
        cohort=dict(target_policies=5,policies=[dict(checkpoint=f'p{i}',training_run=f'run{i}') for i in range(5)])
        return entries,cohort

    def test_exact_4000_count_with_balanced_starts_and_unique_solo_references(self):
        design=phase2_design([f'p{i}' for i in range(5)])
        self.assertEqual((len(design['pairs']),design['switching_episodes'],design['solo_episodes'],design['total_episodes']),(10,4000,500,4500))
        self.assertEqual(design['primary_contrasts'],120)
        self.assertFalse(design['execution_enabled'])
        self.assertEqual(len({r['episode_id'] for r in design['jobs']}),4500)
        starts=Counter((tuple(r['pair']),r['interval'],r['agents'][0]) for r in design['jobs'] if r['kind']=='periodic')
        self.assertEqual(set(starts.values()),{50})
        seed_counts=Counter(r['seeds']['environment'] for r in design['jobs'])
        self.assertEqual(len(seed_counts),100)
        self.assertEqual(set(seed_counts.values()),{45})
        solos=[(r['agents'][0],r['seeds']['environment']) for r in design['jobs'] if r['kind']=='solo']
        self.assertEqual(len(set(solos)),500)

    def test_three_policy_design_has_three_pairs_and_does_not_claim_ten(self):
        design=phase2_design(['a','b','c'])
        self.assertEqual((len(design['pairs']),design['switching_episodes'],design['solo_episodes']),(3,1200,300))

    def test_multiple_snapshots_and_identical_copies_cannot_expand_roster(self):
        entries,cohort=self.fixture()
        self.assertTrue(cohort_status(cohort,entries)['complete'])
        entries['p4']=replace(entries['p4'],training_seed=0)
        with self.assertRaisesRegex(ValueError,'training run'):
            cohort_status(cohort,entries)
        entries,cohort=self.fixture()
        entries['p4']=replace(entries['p4'],copy_of='p0')
        with self.assertRaises(ValueError):
            cohort_status(cohort,entries)
        entries,cohort=self.fixture()
        cohort['policies'][4]['training_run']='run0'
        with self.assertRaisesRegex(ValueError,'training-run'):
            cohort_status(cohort,entries)

    def test_protocol_and_algorithm_mixing_require_separate_design(self):
        for changed in (dict(protocol='classic'),dict(algorithm='M-DQN')):
            entries,cohort=self.fixture()
            entries['p4']=replace(entries['p4'],**changed)
            with self.assertRaisesRegex(ValueError,'separate design'):
                cohort_status(cohort,entries)

    def test_real_incomplete_roster_blocks_phase2_without_creating_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'jobs.json'
            with patch.object(sys,'argv',['staged-study','plan-phase2','--output',str(output)]):
                with self.assertRaisesRegex(ValueError,'2 independent policies are missing'):
                    main()
            self.assertFalse(output.exists())

    def test_odd_seed_count_cannot_claim_balanced_starting_controllers(self):
        with self.assertRaises(ValueError):
            phase2_design(['a','b'],count=99)

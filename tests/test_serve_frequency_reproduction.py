import unittest

from switching.serve_frequency_reproduction import equal_serialized


class SummarySerializationTests(unittest.TestCase):
    def test_controller_tuples_match_their_json_array_representation(self):
        computed = [dict(controllers=("seed0", "seed2"), mean=215.38, ci_low=201.949875)]
        saved = [dict(controllers=["seed0", "seed2"], mean=215.38, ci_low=201.949875)]
        self.assertTrue(equal_serialized(computed, saved))

    def test_numeric_and_controller_order_changes_still_fail(self):
        value = dict(controllers=("seed0", "seed2"), mean=215.38)
        self.assertFalse(equal_serialized(value, dict(controllers=["seed0", "seed2"], mean=215.39)))
        self.assertFalse(equal_serialized(value, dict(controllers=["seed2", "seed0"], mean=215.38)))

import unittest

from switching.frequency_inspection import Approaches, movement


def point(decision, y, lives=5, present=True, x=80, paddle=40):
    return dict(decision=decision, y=y, lives=lives, present=present, x=x, paddle_center=paddle)


class InspectionTests(unittest.TestCase):
    def test_rebound_and_large_gap(self):
        detector = Approaches()
        for p in (point(0, 130), point(1, 145), point(2, 175), point(3, 160)):
            detector.update(p)
        self.assertEqual(len(detector.events), 1)
        self.assertEqual(detector.events[0]["outcome"], "rebound")
        self.assertTrue(detector.events[0]["large_gap"])

    def test_absence_does_not_fabricate_rebound_and_terminal_loss_counts(self):
        detector = Approaches()
        for p in (point(0, 130), point(1, 145), point(2, 9, present=False),
                  point(3, 9, lives=4, present=False)):
            detector.update(p)
        self.assertEqual(detector.events[0]["outcome"], "life_loss")

    def test_censoring_and_strict_gap_boundary(self):
        detector = Approaches()
        detector.update(point(0, 130))
        detector.update(point(1, 145, x=63))
        detector.close("censored", 2)
        self.assertFalse(detector.events[0]["large_gap"])
        self.assertEqual(detector.events[0]["outcome"], "censored")

    def test_no_event_for_upward_entry_or_absent_ball(self):
        detector = Approaches()
        for p in (point(0, 160), point(1, 145), point(2, 130), point(3, 145, present=False)):
            detector.update(p)
        detector.close("censored", 4)
        self.assertEqual(detector.events, [])

    def test_noop_fire_share_immediate_movement_category(self):
        self.assertEqual([movement(a) for a in range(4)], [0, 0, 1, -1])

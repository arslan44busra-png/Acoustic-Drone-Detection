import unittest

from drone_detection.decision import decide


class TestDecision(unittest.TestCase):
    def test_single(self):
        self.assertEqual(decide([.5], .5), ("Drone", 1, 1))
        self.assertEqual(decide([.49], .5), ("No Drone", 0, 1))

    def test_separated(self):
        self.assertEqual(decide([.95, .2, .95], .5), ("No Drone", 1, 2))

    def test_low_mean(self):
        self.assertEqual(decide([.01, .01, .5, .8], .5), ("Drone", 2, 2))

    def test_longest(self):
        self.assertEqual(decide([.8, .9, .7, .1, .8], .7), ("Drone", 3, 2))

    def test_empty(self):
        with self.assertRaises(ValueError):
            decide([], .5)

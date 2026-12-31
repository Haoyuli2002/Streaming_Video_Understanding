import unittest
from observe_early_stop import TrainPatience

class PatienceTests(unittest.TestCase):
    def test_strict_min(self):
        p=TrainPatience()
        self.assertFalse(p.observe(1,1.0))
        for i in range(2,11):
            self.assertFalse(p.observe(i,1.0))
        self.assertTrue(p.observe(11,1.0))
    def test_reset_and_gaps(self):
        p=TrainPatience()
        for i,x in enumerate([2.0,2.1,2.2,2.0,1.99,2.2],1):
            self.assertFalse(p.observe(i,x))
        self.assertEqual((p.best_step,p.stale),(5,1))
        for bad in [(6,1.0),(7,float("nan")),(8,1.1)]:
            with self.assertRaises(ValueError):p.observe(*bad)
        for i in range(7,15):
            self.assertFalse(p.observe(i,2.01))
        self.assertTrue(p.observe(15,2.3))

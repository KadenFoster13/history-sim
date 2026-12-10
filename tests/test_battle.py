import unittest

import numpy as np

from histsim.battle import TACTICS, BattleRules, Force, Ground, battle, tactic_set


class BattleTest(unittest.TestCase):
    def fight(self, a, d, ground=Ground(), n=2000, rules=BattleRules()):
        rng = np.random.default_rng(1)
        return [battle(a, d, ground, rules, rng) for _ in range(n)]

    def test_even_fight_is_a_coin_toss(self):
        res = self.fight(Force(1000), Force(1000))
        self.assertAlmostEqual(np.mean([r.attacker_won for r in res]), 0.5, delta=0.05)

    def test_numbers_and_quality_win(self):
        self.assertGreater(np.mean([r.attacker_won for r in self.fight(Force(3000), Force(1000))]), 0.95)
        self.assertGreater(np.mean([r.attacker_won for r in self.fight(Force(1000, quality=2), Force(1000))]), 0.9)

    def test_loser_loses_more(self):
        for r in self.fight(Force(1000), Force(1000), n=200):
            win, lose = (r.attacker_loss, r.defender_loss) if r.attacker_won else (r.defender_loss, r.attacker_loss)
            self.assertLess(win, lose)

    def test_ground_favours_defender(self):
        res = self.fight(Force(1000), Force(1000), Ground(defence=0.6))
        self.assertLess(np.mean([r.attacker_won for r in res]), 0.15)

    def test_tactic_edge_wears_off_when_adapted(self):
        t = frozenset({0})
        edge = np.mean([r.attacker_won for r in self.fight(Force(1000, tactics=t), Force(1000))])
        met = np.mean([r.attacker_won for r in self.fight(Force(1000, tactics=t), Force(1000, adapted=t))])
        self.assertGreater(edge, 0.8)
        self.assertAlmostEqual(met, 0.5, delta=0.05)

    def test_horse_rules_open_ground(self):
        plain = np.mean([r.attacker_won for r in self.fight(Force(1000, horse=1), Force(1000), Ground(open=1))])
        hills = np.mean([r.attacker_won for r in self.fight(Force(1000, horse=1), Force(1000), Ground(open=0))])
        self.assertGreater(plain, 0.8)
        self.assertLess(hills, 0.2)

    def test_tactic_bits(self):
        self.assertEqual(tactic_set(0b101), frozenset({0, 2}))
        self.assertEqual(len({t.key for t in TACTICS}), len(TACTICS))


if __name__ == "__main__":
    unittest.main()

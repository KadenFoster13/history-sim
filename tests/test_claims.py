import unittest
from types import SimpleNamespace

import numpy as np

from histsim.systems.claims import ClaimMemory

CFG = SimpleNamespace(claim_hold_years=50, claim_min_people=100, claim_min_share=1.0, claim_from=0.1,
                      claim_min_held=0.02, claim_fade_years=150, claim_fade_written_years=600,
                      claim_spent=0.5, claim_spent_years=100, claim_replace=1.0,
                      claim_forget_years=400)


def recs(n, capitals):
    return [None] + [{"capital": capitals.get(i, 0), "ended": None} for i in range(1, n)]


class ClaimTest(unittest.TestCase):
    def setUp(self):
        # Ten cells of 100 people; realm 1 rules them all for 60 years.
        self.mem = ClaimMemory(10)
        self.own = np.ones(10, np.int32)
        self.pop = np.full(10, 100.0)
        self.people = np.array([0, 1000.0, 0, 0])
        self.mem.update(self.own, 0, self.people, CFG)
        self.mem.update(self.own, 60, self.people, CFG)

    def test_remembered_after_holding(self):
        self.assertTrue((self.mem.realm == 1).all())
        fresh = ClaimMemory(10)
        fresh.update(self.own, 0, self.people, CFG)
        fresh.update(self.own, 30, self.people, CFG)
        self.assertTrue((fresh.realm == 0).all())          # 30 years is not enough

    def test_rump_does_not_efface_the_realm(self):
        # Realm 1 (1000 people) breaks; a rump of 400 holds half its land for 100 years.
        self.own[5:] = 2
        people = np.array([0, 500.0, 400.0, 0])
        for y in (70, 120, 170):
            self.mem.update(self.own, y, people, CFG)
        self.assertTrue((self.mem.realm == 1).all())           # still remembered as realm 1
        self.mem.update(self.own, 600, people, CFG)
        self.assertTrue((self.mem.realm[5:] == 2).all())       # ... until the memory is long gone

    def test_heir_claims_the_rest(self):
        # Realm 1 falls; successors 2 (cells 0-5, seated at 0) and 3 (cells 6-9, seated at 6).
        self.own[:6], self.own[6:] = 2, 3
        r = recs(4, {1: 0, 2: 0, 3: 6})
        r[1]["ended"] = 70
        strength, inside, claimed, share, total = self.mem.claims(
            self.own, self.pop, 70, r, {2, 3}, {2: False, 3: False}, CFG)
        self.assertAlmostEqual(share[(2, 1)], 0.6)
        self.assertGreater(strength[(2, 3)], strength[(3, 2)])  # the bigger heir wants it more
        self.assertIn(1, claimed[2])

    def test_claims_fade_and_are_spent(self):
        self.own[:6], self.own[6:] = 2, 3
        r = recs(4, {1: 0, 2: 0, 3: 6})
        r[1]["ended"] = 70
        self.mem.update(self.own, 70, self.people, CFG)
        args = (self.own, self.pop)
        early = self.mem.claims(*args, 70, r, {2, 3}, {2: False, 3: False}, CFG)[0][(2, 3)]
        late = self.mem.claims(*args, 370, r, {2, 3}, {2: False, 3: False}, CFG)[0][(2, 3)]
        wrote = self.mem.claims(*args, 370, r, {2, 3}, {2: True, 3: True}, CFG)[0][(2, 3)]
        self.assertLess(late, early * 0.2)                 # oral memory fades
        self.assertGreater(wrote, late * 3)                # written memory lasts
        self.mem.spend(2, 3, 70, CFG)
        spent = self.mem.claims(*args, 70, r, {2, 3}, {2: False, 3: False}, CFG)[0][(2, 3)]
        self.assertAlmostEqual(spent, early * 0.5)


if __name__ == "__main__":
    unittest.main()

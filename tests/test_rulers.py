"""Checks for rulers and dynasties (systems/rulers.py). Run: python -m unittest discover tests"""
import unittest

import numpy as np

import worldgen

from histsim import Simulation, default_systems
from histsim.config import DEFAULT

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))
SIM = Simulation(WORLD, seed=2, systems=default_systems(), config=DEFAULT)
SIM.run(8500)


class RulerTests(unittest.TestCase):
    def test_reigns_and_houses(self):
        st = SIM.state
        rulers = [r for r in st.tables["rulers"][1:] if r]
        houses = [h for h in st.tables["dynasties"][1:] if h]
        self.assertGreater(len(rulers), 20)
        self.assertGreater(len(houses), 5)
        done = [r for r in rulers if r["to"] is not None and r["end"] != "the state ended"]
        self.assertTrue(done)
        mean = np.mean([r["to"] - r["from"] for r in done])
        self.assertTrue(8 < mean < 40, mean)                    # reigns of a believable length
        for r in rulers:
            for k in ("administration", "martial", "diplomacy", "ambition"):
                self.assertTrue(0 <= r[k] <= 1)
            self.assertTrue(r["name"])
        # Every living named state has a ruler of its own house.
        polity = st.tables["polity"]
        sys_ = st.tables["rulers_system"]
        for sid in polity.alive_ids():
            rec = polity.records[sid]
            if rec["kind"] != "chiefdom":
                r = st.tables["rulers"][int(sys_.ruler[sid])]
                self.assertEqual(r["state"], sid)
                self.assertEqual(r["dynasty"], int(sys_.house[sid]))

    def test_values_act_as_factors(self):
        sys_ = SIM.state.tables["rulers_system"]
        sys_.values[1] = [0.9, 0.1, 0.5, 0.5]
        f = sys_.factor("administration", [1], 0.3)[0]
        self.assertAlmostEqual(f, 1 + 0.3 * 0.8)
        self.assertAlmostEqual(sys_.factor("martial", [1], 0.3)[0], 1 - 0.3 * 0.8)
        self.assertAlmostEqual(sys_.factor("diplomacy", [10 ** 6], 0.5)[0], 1.0)   # unknown state
        self.assertAlmostEqual(sys_.temper(1), 1.0)                                # ambition 0.5: the median temper

    def test_heirs_take_after_parents_in_part(self):
        sys_ = SIM.state.tables["rulers_system"]
        parent = np.array([0.95, 0.95, 0.95, 0.95])
        kids = np.array([sys_._draw(parent=parent) for _ in range(400)])
        self.assertTrue(0.55 < kids[:, 0].mean() < 0.9)        # above average, but regressing to 0.5


class UnionTests(unittest.TestCase):
    def test_a_personal_union_and_its_end(self):
        st = SIM.state
        polity = st.tables["polity"]
        alive = [s for s in polity.alive_ids() if polity.overlord[s] == 0]
        self.assertGreaterEqual(len(alive), 2)
        senior, junior = alive[0], alive[1]
        polity.union(st, junior, senior)
        self.assertEqual(int(polity.overlord[junior]), senior)
        self.assertEqual(polity.records[junior]["unions"][-1][1], senior)
        polity.end_unions(st, senior)
        self.assertEqual(int(polity.overlord[junior]), 0)
        self.assertIn("marriages", st.tables)


if __name__ == "__main__":
    unittest.main()

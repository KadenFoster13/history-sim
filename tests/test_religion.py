"""Checks for religions (systems/religion.py). Run: python -m unittest discover tests"""
import unittest

import numpy as np

import worldgen

from histsim import Simulation, default_systems
from histsim.config import DEFAULT
from histsim.systems.religion import CULT, UNIVERSAL

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))


def _sim():
    sim = Simulation(WORLD, seed=3, systems=default_systems(), config=DEFAULT)
    sim.run(10)
    return sim, next(s for s in sim.systems if s.name == "religion")


class ReligionTests(unittest.TestCase):
    def test_universal_faith_spreads_among_folk_faiths(self):
        sim, rel = _sim()
        st = sim.state
        pop = st.cells["population"].ravel()
        cell = int(np.argmax(pop))
        fid = rel._new_faith(st, UNIVERSAL, cell, int(st.cells["culture"].ravel()[cell]), zeal=1.5)
        st.cells["faith"].ravel()[cell] = fid
        for _ in range(60):
            rel._spread(st)
        follow = st.cells["faith"] == fid
        self.assertGreater(int(follow.sum()), 5)
        self.assertTrue((st.cells["population"][follow] > 0).all())
        rec = st.tables["faiths"][fid]
        self.assertEqual(rec["kind"], "universal")
        self.assertTrue(rec["name"] and rec["deities"] and len(rec["values"]) == 2)

    def test_universal_faiths_resist_each_other(self):
        sim, rel = _sim()
        st = sim.state
        faith = st.cells["faith"]
        people = st.cells["population"] > 0
        cult = int(st.cells["culture"].ravel()[int(np.argmax(st.cells["population"]))])
        a = rel._new_faith(st, UNIVERSAL, 0, cult, zeal=1.0)
        b = rel._new_faith(st, UNIVERSAL, 0, cult, zeal=1.0)
        cols = faith.shape[1]
        left = np.zeros(faith.shape, bool)
        left[:, : cols // 2] = True
        faith[people & left] = a
        start_b = people & ~left
        gains = []
        for other in (0, b):                   # the right half folk, then of another universal faith
            faith[people & ~left] = other
            faith[people & left] = a
            for _ in range(20):
                rel._spread(st)
            gains.append(int(((faith == a) & start_b).sum()))
        self.assertGreater(gains[0], 3 * max(gains[1], 1))

    def test_relation(self):
        sim, rel = _sim()
        st = sim.state
        u1 = rel._new_faith(st, UNIVERSAL, 0, 1)
        u2 = rel._new_faith(st, UNIVERSAL, 0, 1)
        c = rel._new_faith(st, CULT, 0, 1)
        rel.state_faith = np.array([0, u1, u1, u2, c, 0, c])
        self.assertEqual(rel.relation(1, 2), 1)       # one universal faith
        self.assertEqual(rel.relation(1, 3), -1)      # two universal faiths
        self.assertEqual(rel.relation(1, 4), -1)      # universal against a cult
        self.assertEqual(rel.relation(4, 6), 0)       # one cult
        self.assertEqual(rel.relation(1, 5), 0)       # against a folk faith


if __name__ == "__main__":
    unittest.main()

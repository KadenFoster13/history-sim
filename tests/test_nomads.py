"""Checks for phase 6 step 3: steppe surges, conquest dynasties, refugee wars.
Run: python -m unittest discover tests"""
import unittest

import numpy as np
import worldgen

from histsim import Simulation, default_systems
from histsim.agents import Neighbour, Situation, StateAI
from histsim.config import DEFAULT
from histsim.systems.population import FARMING, HERDING

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))


class SurgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Simulation(WORLD, seed=2, systems=default_systems(), config=DEFAULT)
        cls.sim.run(20)
        cls.states = next(s for s in cls.sim.systems if s.name == "states")

    def _nomad_state(self):
        st = self.sim.state
        pop = st.cells["population"]
        cell = int(np.argmax(pop))
        st.cells["state"][:] = 0
        sid = self.states._found(st, cell, radius=2)
        self.states.records[sid]["nomadic"] = True
        return sid

    def test_surge_strengthens_and_then_settles(self):
        st = self.sim.state
        sid = self._nomad_state()
        self.states._summary(st)
        before = float(self.states.military[sid])
        self.states._surge(st, sid)
        self.assertEqual(self.states.cohesion[sid], 1.0)
        self.assertEqual(self.states.surge_until[sid], st.year + st.config.surge_years)
        self.states._summary(st)
        self.assertAlmostEqual(float(self.states.military[sid]), before * st.config.surge_military, delta=before * 1e-6)
        # Its people made farmers: when the surge ends, its rulers take up their ways.
        mask = st.cells["state"] == sid
        st.cells["subsistence"][mask] = FARMING
        st.cells["culture"][mask] = 7
        self.states._settle(st, sid)
        rec = self.states.records[sid]
        self.assertFalse(rec["nomadic"])
        self.assertEqual(rec["culture"], 7)

    def test_herders_do_not_settle(self):
        st = self.sim.state
        sid = self._nomad_state()
        st.cells["subsistence"][st.cells["state"] == sid] = HERDING
        self.states._settle(st, sid)
        self.assertTrue(self.states.records[sid]["nomadic"])


class RefugeeWarTests(unittest.TestCase):
    def test_refugees_make_war_likelier(self):
        cfg = DEFAULT

        def wars(refugees, tries=400):
            ai = StateAI(cfg, np.random.default_rng(5))
            n = 0
            for _ in range(tries):
                sit = Situation(id=1, year=0, power=1.0, cohesion=0.5, aggression=1.0, wars=0)
                sit.neighbours.append(Neighbour(id=2, border=6, ratio=0.6, at_war=False, truce=False, allied=False,
                                                their_wars=0, same_family=False, threat=1.6, refugees=refugees))
                n += any(a == "war" for a, _ in ai.decide(sit, cfg.decision_years))
            return n

        self.assertGreater(wars(0.05), wars(0.0) + 20)


if __name__ == "__main__":
    unittest.main()

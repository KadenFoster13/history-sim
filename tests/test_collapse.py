"""Checks for phase 6 step 4: crowding and famine wear down cohesion; collapses survive a lost capital.
Run: python -m unittest discover tests"""
import dataclasses
import unittest

import numpy as np
import worldgen

from histsim import Simulation, default_systems
from histsim.config import DEFAULT

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))


class CollapseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Simulation(WORLD, seed=3, systems=default_systems(), config=DEFAULT)
        cls.sim.run(20)
        cls.states = next(s for s in cls.sim.systems if s.name == "states")

    def _state(self):
        st = self.sim.state
        pop = st.cells["population"]
        st.cells["state"][:] = 0
        return self.states._found(st, int(np.argmax(pop)), radius=4)

    def _cohesion_after(self, crowded, famine=0.0):
        st = self.sim.state
        sid = self._state()
        self.states._summary(st)
        pop = st.cells["population"]
        st.cells["capacity"] = pop * (1.0 if crowded else 3.0)
        st.tables["famine"] = np.where(st.cells["state"] == sid, pop * famine, 0.0)
        self.states.cohesion[sid] = 0.5
        self.states._update_cohesion(st)
        return float(self.states.cohesion[sid])

    def test_crowding_wears_down_cohesion(self):
        self.assertLess(self._cohesion_after(True), self._cohesion_after(False) - 1e-4)

    def test_famine_breaks_cohesion(self):
        self.assertLess(self._cohesion_after(False, famine=0.05), self._cohesion_after(False) - 0.05)

    def test_collapse_with_lost_capital(self):
        st = self.sim.state
        sid = self._state()
        own = st.cells["state"]
        peopled = np.flatnonzero(st.cells["population"].ravel() > 0)
        own.flat[peopled[:: max(1, len(peopled) // 600)]] = sid   # a big state spread far
        cap = self.states.records[sid]["capital"]
        own.flat[cap] = 0                      # another state has taken the capital
        self.states._summary(st)
        self.states.cohesion[sid] = 0.01
        self.states.worth = np.full_like(self.states.worth, 1e9)   # no land too poor to keep
        cfg = dataclasses.replace(st.config, collapse_min_cells=1)
        st.config, old = cfg, st.config
        try:
            self.states._collapses(st)         # must not fail
            self.assertEqual(self.states.records[sid].get("collapses"), 1)
        finally:
            st.config = old

    def test_conquest_by_a_state_newer_than_the_summary(self):
        # A state founded since the last summary has no entry in `people` yet: taking a
        # capital from it or by it must still work (two crashes seen in Earth runs).
        st = self.sim.state
        own = st.cells["state"]
        loser = self._state()
        self.states._summary(st)
        cells = np.flatnonzero(own.ravel() == loser)
        winner = self.states._found(st, int(cells[0]), radius=0)
        self.assertGreaterEqual(winner, len(self.states.people))     # not summarised yet
        self.assertIsInstance(self.states._notable(loser, winner), bool)
        self.states._capital_falls(st, loser, winner)                 # must not fail


if __name__ == "__main__":
    unittest.main()

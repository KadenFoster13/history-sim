"""Checks for phase 6: epidemics (step 1) and flight from famine (step 2). Run: python -m unittest discover tests"""
import unittest

import numpy as np
import worldgen

from histsim import Simulation, default_systems
from histsim.config import DEFAULT

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))


class EpidemicTests(unittest.TestCase):
    def setUp(self):
        # Outbreaks certain each step, all equally deadly.
        cfg = DEFAULT.copy(epidemic_rate=1e3, epidemics_max_per_step=1, epidemic_deadliness_min=0.2,
                           epidemic_deadliness_tail=1e9, epidemic_trade=0.0)
        self.sim = Simulation(WORLD, seed=1, systems=default_systems(), config=cfg)
        self.sim.run(20)
        st = self.sim.state
        self.disease = next(s for s in self.sim.systems if s.name == "disease")
        land = ~WORLD.ocean & ~WORLD.lake
        rows, cols = np.nonzero(land)
        self.r, self.c = int(rows[len(rows) // 2]), int(cols[len(cols) // 2])
        # A dense patch of people with one big town in the middle.
        pop, area = st.cells["population"], self.disease.area
        r0, r1, c0, c1 = self.r - 3, self.r + 4, self.c - 3, self.c + 4
        pop[r0:r1, c0:c1] = np.where(land[r0:r1, c0:c1], 50 * area[r0:r1, c0:c1], 0)
        st.cells["settlement"][:] = 0
        st.cells["settlement"][self.r, self.c] = 50_000
        st.cells["immunity"][:] = 0

    def test_outbreak_kills_spreads_and_leaves_immunity(self):
        st = self.sim.state
        before = st.cells["population"].copy()
        self.disease.step(st)
        after = st.cells["population"]
        lost = before - after
        self.assertGreater(lost.sum(), 0)
        self.assertTrue((lost >= -1e-3).all())                       # nobody comes back to life
        hit = lost > 0
        self.assertGreater(int(hit.sum()), 1)                         # it spread beyond the town
        self.assertTrue((st.cells["immunity"][hit] == 1).all())       # survivors are immune
        share = lost[self.r, self.c] / before[self.r, self.c]
        self.assertAlmostEqual(share, 0.2, delta=0.01)                # the packed town loses its full share
        rec = st.tables["epidemics"][-1]
        self.assertAlmostEqual(rec["deaths"], lost.sum(), delta=lost.sum() * 0.01 + 1)

    def test_immunity_protects_and_fades(self):
        st = self.sim.state
        st.cells["immunity"][:] = 1.0
        before = st.cells["population"].copy()
        self.disease.step(st)                                         # immunity halves once, then the outbreak
        lost = (before - st.cells["population"])[self.r, self.c] / before[self.r, self.c]
        kept = 0.5 ** (st.config.step_years / st.config.immunity_half_life)
        self.assertAlmostEqual(lost, 0.2 * (1 - kept), delta=0.01)


class FlightTests(unittest.TestCase):
    def test_flight_moves_people_without_losing_any(self):
        from histsim.systems.population import _flee
        rng = np.random.default_rng(3)
        cap = rng.uniform(0, 100, (40, 80))
        pop = cap * rng.uniform(0.2, 1.0, cap.shape)
        pop[10:15, 20:25] = cap[10:15, 20:25] * 3            # a stricken patch
        before = pop.sum()
        out, died = _flee(pop, cap, 0.5, 4)
        self.assertAlmostEqual(pop.sum(), before, delta=before * 1e-9)
        self.assertGreater(out[10:15, 20:25].sum(), 0)
        self.assertEqual(float(died.sum()), 0.0)

    def test_some_die_on_the_way(self):
        from histsim.systems.population import _flee
        rng = np.random.default_rng(3)
        cap = rng.uniform(0, 100, (40, 80))
        pop = cap * rng.uniform(0.2, 1.0, cap.shape)
        pop[10:15, 20:25] = cap[10:15, 20:25] * 3
        before = pop.sum()
        out, died = _flee(pop, cap, 0.5, 4, deaths=0.33)
        self.assertAlmostEqual(float(died.sum()), 0.33 * float(out.sum()), delta=1e-6 * before)
        self.assertAlmostEqual(pop.sum(), before - died.sum(), delta=before * 1e-9)


if __name__ == "__main__":
    unittest.main()

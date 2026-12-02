"""Checks for who tames animals (farming.KEEPERS) and staple-led spread (farming.STAPLES).
Run: python -m unittest discover tests"""
import unittest

import numpy as np

import worldgen
from worldgen import SPECIES

from histsim import Simulation, default_systems
from histsim.config import DEFAULT
from histsim.systems.farming import KEEPERS, STAPLES

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))
KEYS = [s.key for s in SPECIES]


class KeeperTests(unittest.TestCase):
    def test_keepers_are_animals_and_staples_are_crops(self):
        kinds = {s.key: s.kind for s in SPECIES}
        for key, who in KEEPERS.items():
            self.assertEqual(kinds[key], "animal")
            self.assertIn(who, ("farmers", "herders"))
        for key in STAPLES:
            self.assertEqual(kinds[key], "crop")

    def test_farm_animals_wait_for_crops(self):
        # With no odds left for people who don't farm, no farm animal is tamed before the
        # first crop, and no horse or camel before the first herd.
        cfg = DEFAULT.copy(animal_keeper_share=0.0)
        sim = Simulation(WORLD, seed=4, systems=default_systems(), config=cfg)
        sim.run(4000)
        recs = sim.state.tables["domestications"]
        crops = [r["year"] for r in recs if SPECIES[KEYS.index(r["species"])].kind == "crop"]
        herds = [r["year"] for r in recs if SPECIES[KEYS.index(r["species"])].kind == "animal"]
        for r in recs:
            who = KEEPERS.get(r["species"])
            if who == "farmers":
                self.assertTrue(crops and min(crops) <= r["year"], r)
            elif who == "herders":
                self.assertTrue(herds and min(herds) < r["year"], r)


class StapleTests(unittest.TestCase):
    def test_followers_lead_weakly(self):
        sim = Simulation(WORLD, seed=1, systems=default_systems(), config=DEFAULT)
        sim.run(1)                                   # set up on the first step
        farming = next(s for s in sim.systems if s.name == "farming")
        for k, sp in enumerate(SPECIES):
            expect = DEFAULT.follower_lead if sp.kind == "crop" and sp.key not in STAPLES else 1.0
            self.assertAlmostEqual(float(farming._lead[k]), expect, places=6, msg=sp.key)


if __name__ == "__main__":
    unittest.main()


class WildHarvestTests(unittest.TestCase):
    def test_wild_staples_feed_foragers(self):
        from histsim.systems.population import wild_harvest
        harvest = wild_harvest(WORLD)
        self.assertGreater(float(harvest.max()), 0.5)                  # some native wild grain
        self.assertTrue(((harvest >= 0) & (harvest <= 1)).all())
        caps = []
        for bonus in (0.0, 1.0):
            sim = Simulation(WORLD, seed=1, systems=default_systems(), config=DEFAULT.copy(wild_harvest_bonus=bonus))
            sim.run(1)
            caps.append(sim.state.cells["forager_capacity"].copy())
        used = sim.state.tables["wild_harvest"]       # as the sim uses it (exposed shelf filled in)
        self.assertTrue((caps[1][used > 0.5] > caps[0][used > 0.5]).any())
        self.assertTrue(np.allclose(caps[1][used == 0], caps[0][used == 0]))


class SoilTests(unittest.TestCase):
    def test_hard_work_wears_soil_and_livestock_dung_keeps_it(self):
        # With no methods known (tech cleared below) the hoe alone works land only lightly,
        # which barely wears it; count that as full work here (soil_work_ref).
        sim = Simulation(WORLD, seed=1, systems=default_systems(), config=DEFAULT.copy(soil_work_ref=0.5))
        sim.run(10)
        st = sim.state
        farming = next(s for s in sim.systems if s.name == "farming")
        land = ~WORLD.ocean & ~WORLD.lake
        poor = land & (farming._wear > 0.5) & (farming.flood < 0.05)
        self.assertTrue(poor.any())
        crop = next(k for k, sp in enumerate(SPECIES) if sp.key == "temperate_grain")
        cattle = next(k for k, sp in enumerate(SPECIES) if sp.key == "cattle")
        st.cells["subsistence"][poor] = 3
        st.cells["intensity"][poor] = 1.0
        if "tech" in st.cells:
            st.cells["tech"][:] = 0
        results = []
        for bits in ((1 << crop), (1 << crop) | (1 << cattle)):
            st.cells["tamed"][poor] = bits
            st.cells["soil"][:] = 1.0
            for _ in range(40):
                farming._wear_soil(st)
            results.append(float(st.cells["soil"][poor].mean()))
        self.assertLess(results[0], 0.9)                 # worn without dung
        self.assertGreater(results[1], results[0])       # livestock keeps soil
        self.assertTrue((st.cells["soil"] >= DEFAULT.soil_floor - 1e-6).all())


class DairyTests(unittest.TestCase):
    def test_milked_herds_feed_more(self):
        from histsim.tech import bit
        sim = Simulation(WORLD, seed=1, systems=default_systems(), config=DEFAULT)
        sim.run(10)
        st = sim.state
        farming = next(s for s in sim.systems if s.name == "farming")
        cattle = next(k for k, sp in enumerate(SPECIES) if sp.key == "cattle")
        open_land = (farming.grazing > 0.5) & ~WORLD.ocean & ~WORLD.lake
        self.assertTrue(open_land.any())
        st.cells["tamed"][open_land] = 1 << cattle
        st.cells["maturity"][cattle][open_land] = 1.0       # well-bred herds
        land = ~WORLD.ocean & ~WORLD.lake
        forage = st.cells["forager_capacity"]
        caps = []
        for known in (0, bit("dairying")):
            st.cells["tech"][:] = np.uint64(known)
            caps.append(farming.capacity(st, forage, land)[0].copy())
        self.assertTrue((caps[1][open_land] >= caps[0][open_land] - 1e-3).all())
        self.assertGreater(float(caps[1][open_land].sum()), float(caps[0][open_land].sum()))


class LadderTests(unittest.TestCase):
    def test_methods_raise_the_ceiling_without_a_jump(self):
        from histsim.tech import bit
        sim = Simulation(WORLD, seed=1, systems=default_systems(), config=DEFAULT)
        sim.run(10)
        st = sim.state
        farming = next(s for s in sim.systems if s.name == "farming")
        land = ~WORLD.ocean & ~WORLD.lake & (farming.arable_eff > 0.3) & (farming.flood < 0.05)
        st.cells["tech"][:] = 0
        hoe = farming.ceiling(st)
        st.cells["tech"][:] = np.uint64(bit("plough") | bit("manuring") | bit("iron"))
        more = farming.ceiling(st)
        self.assertTrue((more[land] > hoe[land]).all())
        # A method arriving keeps the worked level: what the land feeds doesn't jump.
        st.cells["tech"][:] = 0
        st.cells["intensity"][land] = 0.5
        farming._last_methods = None
        farming._keep_worked_level(st, st.cells["intensity"])
        worked = (hoe - 1) * st.cells["intensity"]
        st.cells["tech"][:] = np.uint64(bit("plough") | bit("manuring") | bit("iron"))
        farming._keep_worked_level(st, st.cells["intensity"])
        after = (more - 1) * st.cells["intensity"]
        self.assertTrue(np.allclose(after[land], worked[land], rtol=1e-4))

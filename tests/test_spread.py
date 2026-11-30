"""Checks for who tames animals (farming.KEEPERS) and staple-led spread (farming.STAPLES).
Run: python -m unittest discover tests"""
import unittest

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

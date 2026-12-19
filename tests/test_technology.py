"""Checks for phase 4 step 1: technology found, spread and lost. Run: python -m unittest discover tests"""
import unittest

import numpy as np
import worldgen

from histsim import Simulation, default_systems
from histsim.config import DEFAULT
from histsim.tech import INDEX, NEEDS, TECHS, age_of, bit, known_list

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))


def run(config=DEFAULT, years=600, systems=None, seed=1):
    sim = Simulation(WORLD, seed=seed, systems=systems or default_systems(), config=config)
    sim.run(years)
    return sim


class WebTests(unittest.TestCase):
    def test_web_is_consistent(self):
        self.assertLessEqual(len(TECHS), 64)
        for i, t in enumerate(TECHS):
            self.assertEqual(INDEX[t.key], i)
            for p in t.prereqs:
                self.assertLess(INDEX[p], i)           # prerequisites come first
            for n in t.find_needs + t.keep_needs:
                self.assertIn(n, NEEDS)
        mask = bit("copper") | bit("bronze") | bit("writing")
        self.assertEqual([t.key for t in known_list(mask)], ["copper", "bronze", "writing"])
        self.assertEqual(int(age_of(mask)), 2)          # bronze age
        self.assertEqual(int(age_of(bit("pottery"))), 0)


class TechnologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Technologies found a thousand times more readily, so a short run shows them.
        cls.sim = run(DEFAULT.copy(tech_years=1.0), years=600)

    def test_found_and_spread(self):
        st = self.sim.state
        tech = st.cells["tech"]
        pottery = (tech & np.uint64(bit("pottery"))) != 0
        self.assertTrue(pottery.any())
        self.assertGreater(st.stats["know_pottery"], 0.05)
        inventions = st.tables["inventions"]
        self.assertTrue(any(i["tech"] == "pottery" and i["first"] for i in inventions))
        self.assertTrue(any(e["kind"] == "technology" for e in st.events) or inventions)
        # Every invention is far from the others of the same technology.
        from histsim.systems.geo import great_circle_km
        xyz = np.stack(WORLD.grid.xyz, axis=-1)
        pots = [i for i in inventions if i["tech"] == "pottery"]
        for a in range(len(pots)):
            for b in range(a + 1, len(pots)):
                d = great_circle_km(xyz[pots[a]["row"], pots[a]["col"]], xyz[pots[b]["row"], pots[b]["col"]])
                self.assertGreater(float(d), DEFAULT.tech_independent_km - 1)

    def test_only_where_it_can_be_used(self):
        st = self.sim.state
        tech = st.cells["tech"]
        self.assertFalse((tech[st.cells["population"] <= 0] != 0).any())   # nobody, no knowledge
        system = st.tables["technology"]
        for key, need in (("copper", "copper_near"), ("bronze", "tin_near")):
            has = ((tech & np.uint64(bit(key))) != 0).ravel()
            self.assertFalse((has & ~system.static[need]).any(), key)

    def test_lost_without_keepers(self):
        st = self.sim.state
        system = st.tables["technology"]
        tech = st.cells["tech"]
        tech[:] = np.where(st.cells["population"] > 0, np.uint64(bit("writing") | bit("counting")), 0)
        st.cells["settlement"][:] = 0                       # no towns anywhere: nobody keeps writing
        before = int(((tech & np.uint64(bit("writing"))) != 0).sum())
        for _ in range(int(1000 / system.every)):          # ~7 half-lives
            system.step(st)
            st.cells["settlement"][:] = 0
        after = int(((tech & np.uint64(bit("writing"))) != 0).sum())
        self.assertLess(after, 0.03 * before)

    def test_pottery_alone_changes_nothing(self):
        # In the first centuries only pottery is known, which has no effect yet: the rest of
        # history is the same with or without the technology system.
        without = [s for s in default_systems() if s.name != "technology"]
        a = run(DEFAULT.copy(tech_years=1.0), years=300)
        b = run(DEFAULT.copy(tech_years=1.0), years=300, systems=without)
        np.testing.assert_array_equal(a.state.cells["population"], b.state.cells["population"])
        np.testing.assert_array_equal(a.state.cells["culture"], b.state.cells["culture"])


class ExperienceTests(unittest.TestCase):
    """0.54: metals and field methods wait on experience gained by practice, and come
    sooner where they answer a need."""
    @classmethod
    def setUpClass(cls):
        cls.sim = run(DEFAULT.copy(tech_years=1.0), years=300)

    def test_experience_by_practice(self):
        st = self.sim.state
        system = st.tables["technology"]
        self.assertIn(INDEX["iron"], system.xp)
        self.assertIn(INDEX["heavy_plough"], system.xp)
        self.assertIn(INDEX["writing"], system.xp)           # 0.58: kept by practice in towns
        self.assertNotIn(INDEX["law"], system.xp)            # other ideas keep the world clock
        i = INDEX["iron"]
        xp = system.xp[i]
        peopled = st.cells["population"].ravel() > 0
        xp[:] = 0
        xp[~peopled] = 100.0
        far = ~peopled & (np.arange(xp.size) % 7 == 0)        # some empty cells
        tech = st.cells["tech"].ravel()
        tech &= ~np.uint64(bit("iron"))
        # Everyone may practise everything for this one step (no smiths yet by year 300).
        system._allowed = lambda needs, known, bits: np.full(len(known), np.uint64(2 ** 64 - 1))
        try:
            system.step(st)
        finally:
            del system._allowed
        dt = system.every
        grown = xp[peopled]
        self.assertTrue((grown > 0).all())                    # everyone with people practises
        self.assertLessEqual(float(grown.max()), dt + 100.0)  # at most a year a year (+ shared)
        # Unpeopled cells far from anyone fade toward nothing.
        lone = far & (xp < 100.0)
        self.assertTrue(lone.any())
        self.assertTrue(np.allclose(xp[lone], 100.0 * 0.5 ** (dt / st.config.tech_practice_fade), rtol=1e-4))
        # Too little experience: not found, however readily it would be.
        self.assertFalse(((tech & np.uint64(bit("iron"))) != 0).any())

    def test_need_weights(self):
        st = self.sim.state
        system = st.tables["technology"]
        cfg = st.config
        f = cfg.tech_need_floor
        idx = np.flatnonzero(st.cells["population"].ravel() > 0)[:4]
        where = np.arange(len(idx))
        needs = {"herds": np.array([True, False, True, False]), "milkers": np.array([False, True, False, True])}
        rot = system._need(st, TECHS[INDEX["rotation"]], needs, np.zeros(4, np.uint64), idx, where)
        np.testing.assert_allclose(rot, [1, f, 1, f])
        man = system._need(st, TECHS[INDEX["manuring"]], needs, np.zeros(4, np.uint64), idx, where)
        np.testing.assert_allclose(man, [f, 1, f, 1])
        heavy = np.asarray(st.tables["farming"].heavy, float).ravel()[idx]
        hp = system._need(st, TECHS[INDEX["heavy_plough"]], needs, np.zeros(4, np.uint64), idx, where)
        np.testing.assert_allclose(hp, f + (1 - f) * heavy)
        # Iron: bronze users with no tin of their own want it most.
        own = system.static["own_tin"]
        saved = own[idx].copy()
        try:
            own[idx] = [True, False, True, False]
            known = np.array([bit("bronze"), bit("bronze"), 0, 0], np.uint64)
            iron = system._need(st, TECHS[INDEX["iron"]], needs, known, idx, where)
            np.testing.assert_allclose(iron, [1, 1 + cfg.tech_iron_tin_need, 1, 1])
        finally:
            own[idx] = saved


class FarmingAndTownTests(unittest.TestCase):
    """Phase 4 step 3: farming technology, places fed by what can be brought to them, and
    the ladder of smaller towns."""

    @classmethod
    def setUpClass(cls):
        cls.sim = run(years=8000)                 # to 2000 BCE: farming, towns, states

    def test_farming_technology_raises_ceilings(self):
        st = self.sim.state
        farming = st.tables["farming"]
        tech = st.cells["tech"]
        saved = tech.copy()
        try:
            tech[:] = 0
            before = farming.ceiling(st)
            tech[:] = np.uint64(bit("plough") | bit("manuring") | bit("canals") | bit("terraces"))
            after = farming.ceiling(st)
            self.assertTrue((after >= before - 1e-5).all())
            rainfed = (farming.flood < 0.05) & (farming.irrigable < 0.05) & (before > 1.5)
            self.assertTrue((after[rainfed] > before[rainfed]).all())          # plough, manure
            dry = (farming.irrigable > 0.5) & (farming.dryness > 0.5) & (farming.flood < 0.05)
            if dry.any():
                self.assertGreater(float(after[dry].mean()), 2 * float(before[dry].mean()))   # canals
        finally:
            tech[:] = saved

    def test_places_are_fed(self):
        st = self.sim.state
        system = next(s for s in self.sim.systems if s.name == "settlements")
        size = st.cells["settlement"]
        main = size >= st.config.town_min
        # Main places grow toward what their food feeds (one that lost its food shrinks over time).
        if main.any():
            self.assertLess(float(np.median(size[main] / np.maximum(system.fed[main], 1))), 1.05)
        # Carts, sails and seagoing ships make food cheaper to carry, never dearer.
        trade = next(s for s in self.sim.systems if s.name == "trade")
        tech = st.cells["tech"]
        saved = tech.copy()
        try:
            tech[:] = 0
            low = trade.freight_graph(st)
            tech[:] = np.uint64(bit("wheel") | bit("sailing") | bit("seagoing"))
            high = trade.freight_graph(st)
            self.assertTrue((high.data <= low.data + 1e-9).all())
            self.assertLess(float(high.data.sum()), float(low.data.sum()))
        finally:
            tech[:] = saved

    def test_ladder_of_towns(self):
        st = self.sim.state
        small = st.cells["small_towns"]
        self.assertTrue((small >= 0).all())
        self.assertGreater(float(small.sum()), 0)
        self.assertGreater(st.stats["towns"], st.stats["named_towns"])    # many unnamed small towns
        self.assertGreaterEqual(st.stats["cities"], st.stats["cities_100k"])


class RelayTests(unittest.TestCase):
    """0.55: prestige stones go hand to hand to towns; the paths are corridors, which carry tin
    farther, and which break when the people along them go."""
    @classmethod
    def setUpClass(cls):
        cls.sim = run(years=300)

    def _line(self):
        land = ~WORLD.ocean & ~WORLD.lake
        h, w = land.shape
        for r in range(h // 4, 3 * h // 4):
            n = 0
            for c in range(w - 1):
                n = n + 1 if land[r, c] else 0
                if n >= 14:
                    return r, c - 13, c
        self.skipTest("no long row of land")

    def test_corridor_carries_tin(self):
        from dataclasses import replace
        from histsim.systems.geo import cell_area_km2
        from histsim.systems.mining import BIT
        st = self.sim.state
        trade, mining = st.tables["trade"], st.tables["mining"]
        r, c0, c1 = self._line()
        pop, size, found = st.cells["population"], st.cells["settlement"], st.cells["found"]
        saved = (pop.copy(), size.copy(), found.copy(), WORLD.stones.copy(), mining.rich["tin"].copy(), st.config)
        try:
            pop[:] = 0
            size[:] = 0
            area = np.asarray(cell_area_km2(WORLD), float)
            pop[r, c0:c1 + 1] = 5 * area[r, c0:c1 + 1]            # a line of villages
            WORLD.stones[:] = 0
            WORLD.stones[r, c0] = 1.0                                # stones at one end
            size[r, c1] = 5000.0                                     # a town at the other
            mining.rich["tin"][:] = 0
            mining.rich["tin"][r, c0] = 0.5                          # found tin beside the stones
            found[r, c0] |= np.uint8(1 << BIT["tin"])
            base = trade.base[r]
            kpp = WORLD.grid.km_per_px * np.cos(np.radians(WORLD.grid.lat[r, 0]))
            line = float(sum(kpp * 0.5 * (base[c] + base[c + 1]) for c in range(c0, c1)))
            trade.__dict__.pop("_stone_patch", None)
            st.config = replace(saved[5], relay_stone_km=2 * line, relay_metal_km=0.6 * line, relay_corridor=0.25)
            trade._relay(st)
            road = trade.corridor.reshape(st.shape)
            self.assertTrue(road[r, c0:c1 + 1].all())                # the road runs along the villages
            self.assertEqual(int(road.sum()), c1 - c0 + 1)
            self.assertTrue(trade.relay["tin_near"].reshape(st.shape)[r, c1])     # tin reaches the town
            st.config = replace(st.config, relay_corridor=1.0)
            trade._relay(st)
            self.assertFalse(trade.relay["tin_near"].reshape(st.shape)[r, c1])    # not without the road
            mid = (c0 + c1) // 2
            pop[r, mid - 1:mid + 2] = 0                                # the people in the middle go
            trade._relay(st)
            self.assertFalse(trade.corridor.any())                     # and the road breaks
        finally:
            pop[:], size[:], found[:] = saved[0], saved[1], saved[2]
            WORLD.stones[:] = saved[3]
            mining.rich["tin"][:] = saved[4]
            st.config = saved[5]
            trade.__dict__.pop("_stone_patch", None)


class TradeTests(unittest.TestCase):
    """Phase 4 step 4: routes between towns, goods and knowledge along them."""

    @classmethod
    def setUpClass(cls):
        cls.sim = run(years=9000)                 # to 1000 BCE

    def test_routes_link_towns(self):
        st = self.sim.state
        trade = st.tables["trade"]
        self.assertTrue(trade.links)
        towns = set(int(t) for t in trade.towns)     # (routes are worked out every 50 years)
        for a, b, v in trade.links:
            self.assertNotEqual(a, b)
            self.assertIn(a, towns)
            self.assertIn(b, towns)
            self.assertGreaterEqual(v, 0)
        t = st.cells["trade"]
        self.assertTrue((t >= 0).all())
        self.assertFalse((t[~trade.mask] > 0).any())          # on land or coastal waters only
        self.assertGreater(st.stats["longest_trade_km"], 0)

    def test_sailing_and_roads_cut_costs(self):
        st = self.sim.state
        trade = st.tables["trade"]
        tech = st.cells["tech"]
        saved = tech.copy()
        try:
            tech[:] = 0
            slow = trade._costs(st, tech)
            tech[:] = np.uint64(bit("sailing") | bit("wheel"))
            fast = trade._costs(st, tech)
        finally:
            tech[:] = saved
        sea = trade.coast_sea.ravel()
        self.assertTrue((fast[sea] < slow[sea]).all())
        land = trade.land.ravel()
        self.assertTrue((fast[land] <= slow[land]).all())
        self.assertTrue((fast[land] < slow[land]).any())

    def test_goods_and_knowledge_travel(self):
        st = self.sim.state
        trade = st.tables["trade"]
        system = st.tables["technology"]
        for g, arrived in trade.goods.items():
            self.assertEqual(arrived.dtype, bool)
            self.assertEqual(arrived.shape, system.static[g].shape)
        # What a town is offered is what its partners know (routes are worked out every 50
        # years and knowledge can fade in between, so work them out again now).
        trade.step(st)
        tech = st.cells["tech"].ravel()
        partners = {}
        for a, b, _ in trade.links:
            partners.setdefault(a, 0)
            partners.setdefault(b, 0)
            partners[a] |= int(tech[b])
            partners[b] |= int(tech[a])
        for cell, known in partners.items():
            self.assertEqual(int(trade.offer[cell]) & ~known, 0)

    def test_valuable_goods_add_long_flows(self):
        st = self.sim.state
        trade = st.tables["trade"]
        supply = trade._supply(st)
        for g in ("crafts", "salt", "grain"):
            self.assertIn(g, supply)
            self.assertTrue((supply[g] >= 0).all())
        self.assertGreater(trade.goods_volume, 0)


if __name__ == "__main__":
    unittest.main()

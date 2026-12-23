"""Checks for phase 3: states, war, peace and breakup. Run: python -m unittest discover tests"""
import copy
import unittest
from unittest import mock

import numpy as np
import worldgen

from histsim import Simulation, default_systems
from histsim.agents import Neighbour, Situation, StateAI
from histsim.config import DEFAULT

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))
SIM = Simulation(WORLD, seed=1, systems=default_systems())
SIM.run(9000)        # to 1000 BCE: states, wars and breakups have happened


class StateTests(unittest.TestCase):
    def test_states_rule_people(self):
        st = SIM.state
        own, pop = st.cells["state"], st.cells["population"]
        self.assertGreater(st.stats["states"], 5)
        self.assertGreater(st.stats["kingdoms"], 1)
        self.assertTrue((pop[own > 0] > 0).all())          # no state rules empty land
        records = st.tables["states"]
        for sid in np.unique(own[own > 0]):
            rec = records[sid]
            self.assertIsNone(rec["ended"])
            self.assertEqual(own.flat[rec["capital"]], sid)  # every living state holds its capital
            self.assertTrue(rec["name"] and rec["title"])

    def test_hemmed_in_farmland(self):
        sim = Simulation(WORLD, seed=2, systems=default_systems())
        sim._setup()
        circ = sim.state.tables["polity"].circumscribed
        self.assertTrue(((circ >= 0) & (circ <= 1)).all())
        self.assertGreater(circ.max(), 0.5)                  # some farmland is hemmed in
        self.assertEqual(circ[WORLD.ocean].max(), 0)

    def test_no_states_before_ranking(self):
        sim = Simulation(WORLD, seed=1, systems=default_systems())
        sim.run(3000)                    # farming begins ~600: ranks take millennia to grow
        self.assertEqual(sim.state.stats["states"], 0)
        sim.run(4500)
        st = sim.state
        rank = st.cells["ranking"]
        self.assertTrue(((rank >= 0) & (rank <= 1)).all())
        self.assertEqual(rank[st.cells["population"] <= 0].max(), 0)
        for rec in st.tables["states"][1:]:    # chiefs rose only among ranked people
            if rec is not None and rec["ended"] is None and not rec.get("nomadic"):
                self.assertGreater(rank.flat[rec["capital"]], 0.3)

    def test_wars_are_recorded(self):
        wars = SIM.state.tables["wars"]
        self.assertTrue(wars)
        for war in wars:
            self.assertFalse(set(war["attackers"]) & set(war["defenders"]))
            if war["ended"] is not None:
                self.assertIn(war["outcome"], ("attacker", "defender", "stalemate"))
                self.assertGreaterEqual(war["ended"], war["started"])

    def test_absorbing_covers_states_just_founded(self):
        """A state founded on another's land since the last summary (a migration) must be inside
        the per-state arrays the compiled kernel reads: past their end it reads stray memory,
        and the same seeds stop giving the same history."""
        from histsim.systems import states as module
        sim = copy.deepcopy(SIM, {id(WORLD): WORLD})
        state, polity = sim.state, sim.state.tables["polity"]
        own, pop = state.cells["state"], state.cells["population"]
        polity._summary(state)
        # Two neighbouring cells of one state: one becomes the new state, the other stateless.
        east = np.roll(own, -1, 1)
        seats = [polity.records[s]["capital"] for s in polity.alive_ids()]
        pair = (own > 0) & (east == own) & (polity.local > 0)
        pair.flat[seats] = False
        r, c = np.argwhere(pair)[0]
        self.assertGreater(pop[r, c], 0)
        sid = polity._found(state, int(r * own.shape[1] + c), 0, cells=np.array([r * own.shape[1] + c]))
        for y, x in ((r, (c + 1) % own.shape[1]), (r, c - 1), (r - 1, c), (r + 1, c)):
            if pop[y, x] > 0:
                own[y, x] = 0
        self.assertGreaterEqual(sid, len(polity.cell_count))      # not in any summary yet
        polity._refresh_new(state)
        seen = {}
        kernel = module._absorb_kernel

        def spy(*args):
            kernel(*args)
            seen.update(own=args[0].copy(), expanding=args[5], room=args[6], owner=args[-2], chance=args[-1])

        with mock.patch.object(module, "_absorb_kernel", spy):
            polity._absorb(state)
        self.assertGreater(len(seen["expanding"]), seen["own"].max())
        self.assertGreater(len(seen["room"]), seen["own"].max())
        new = seen["owner"] == sid
        self.assertTrue(new.any())                                # it is some village's strongest neighbour,
        self.assertEqual(seen["chance"][new].max(), 0)            # but takes nothing before it is counted

    def test_overseas_settlements_go_to_their_own_founder(self):
        """A coast across the water from a state founded since the last summary must not be
        settled in another state's name; once the state is counted, it settles it itself."""
        sim = copy.deepcopy(SIM, {id(WORLD): WORLD})
        state, polity = sim.state, sim.state.tables["polity"]
        own, pop = state.cells["state"], state.cells["population"]
        polity._summary(state)
        seats = [polity.records[s]["capital"] for s in polity.alive_ids()]
        port = polity.coast & (own > 0) & (pop > 0)
        port.flat[seats] = False
        home = int(np.flatnonzero(port)[0])
        shore = np.flatnonzero(polity.coast & (pop > 0))
        shore = int(shore[shore != home][-1])
        # The last state counted lives by the sea: the one that would wrongly get the coast.
        last = np.flatnonzero(port)
        own.flat[int(last[(last != home) & (last != shore)][0])] = len(polity.people) - 1
        own.flat[shore] = 0
        sid = polity._found(state, home, 0, cells=np.array([home]))
        own.flat[shore] = 0
        self.assertGreaterEqual(sid, len(polity.people))          # not in any summary yet
        polity._sea_free = np.array([[shore, home]])
        polity._creep = lambda state: np.full(own.shape, state.config.creep_pace)
        state.config = copy.copy(state.config)
        object.__setattr__(state.config, "sea_settle_rate", 1e9)  # certain, wherever it may happen
        polity._sea_settle(state)
        self.assertEqual(own.flat[shore], 0)
        polity._summary(state)
        polity._sea_settle(state)
        self.assertEqual(own.flat[shore], sid)

    def test_ended_states_hold_nothing(self):
        own = SIM.state.cells["state"]
        ended = [s["id"] for s in SIM.state.tables["states"][1:] if s and s["ended"] is not None]
        self.assertFalse(np.isin(own, ended).any())


    def test_empires_rule_others(self):
        # An empire is big, has officials and rules others; a realm of one people is a kingdom.
        st = SIM.state
        polity = st.tables["polity"]
        n = len(polity.records)
        others, fams = polity._peoples_ruled(st, n)
        self.assertEqual(len(others), n)
        self.assertTrue((others >= 0).all() and (fams >= 1).sum() > 0)   # every peopled state has its own family
        for sid in polity.alive_ids():
            if polity.records[sid]["kind"] == "empire":
                realm = polity.people[sid] + polity.people[:n][polity.overlord[:n] == sid].sum()
                self.assertGreaterEqual(realm, DEFAULT.empire_min_people * DEFAULT.empire_keep * 0.5)

    def test_coarse_fronts(self):
        # A 100 km cell is two ~50 km cells deep: open country, then its defended core.
        from histsim.systems.states import States
        s = States()
        s.scale = 2.0
        push = np.zeros(3, np.float32)
        open_d = np.zeros(3, np.float32)
        core = np.array([0.0, 0.5, 2.0], np.float32)
        p = s._coarse_take(0.6, push, open_d, core)
        self.assertAlmostEqual(float(p[0]), 0.15, places=5)     # undefended: half the rate
        q_open, q_core = 0.3, 0.6 / (1 + np.exp(3 * 2.0))
        self.assertAlmostEqual(float(p[2]), 1 / (1 / q_open + 1 / q_core), places=5)
        self.assertTrue(p[0] > p[1] > p[2])


class GrowthTests(unittest.TestCase):
    """Phase 4 step 2: the technology of rule, expansion in pulses, land by its worth,
    chiefdoms that dissolve, land falling back."""

    def test_technology_of_rule(self):
        from histsim.tech import bit
        st = SIM.state
        polity = st.tables["polity"]
        polity._summary(st)
        sid = max(polity.alive_ids(), key=lambda s: polity.people[s])
        cap = st.tables["states"][sid]["capital"]
        tech = st.cells["tech"]
        saved = tech.flat[cap]
        try:
            tech.flat[cap] = 0
            polity._summary(st)
            reach0, army0 = polity.reach[sid], polity.military[sid]
            tech.flat[cap] = np.uint64(bit("writing") | bit("bureaucracy") | bit("roads") | bit("bronze")
                                       | bit("copper") | bit("counting") | bit("wheel"))
            polity._summary(st)
            self.assertGreater(polity.reach[sid], reach0 * 1.5)       # records, officials, roads
            self.assertGreater(polity.military[sid], army0 * 1.2)     # bronze weapons
            self.assertEqual(polity.knows["bureaucracy"][sid], 1)
        finally:
            tech.flat[cap] = saved
            polity._summary(st)

    def test_expansion_comes_in_pulses(self):
        polity = SIM.state.tables["polity"]
        sid = next(polity.alive_ids())
        drive, gained = polity.drive[sid], polity.gained[sid]
        try:
            polity.drive[sid], polity.gained[sid] = 1.0, 0.0
            self.assertEqual(float(polity._expanding(np.array([sid]))[0]), 1.0)     # a young dynasty
            polity.gained[sid] = 1.0
            self.assertLess(float(polity._expanding(np.array([sid]))[0]), 0.5)      # digesting its gains
            polity.drive[sid], polity.gained[sid] = 0.1, 0.0
            self.assertEqual(float(polity._expanding(np.array([sid]))[0]), 0.0)     # an old one holds
        finally:
            polity.drive[sid], polity.gained[sid] = drive, gained

    def test_land_is_taken_for_its_worth(self):
        from histsim.systems.population import FARMING, FORAGING
        st = SIM.state
        polity = st.tables["polity"]
        polity._summary(st)
        mode, pop = st.cells["subsistence"], st.cells["population"]
        farm, forage = (mode == FARMING) & (pop > 0), (mode == FORAGING) & (pop > 0)
        self.assertGreater(np.median(polity.worth[farm]), 5 * np.median(polity.worth[forage]))
        self.assertTrue(((polity.worth >= 0) & (polity.worth <= 1)).all())

    def test_kinds_are_recorded(self):
        for rec in SIM.state.tables["states"][1:]:
            self.assertEqual(rec["kinds"][0][0], rec["founded"])
            self.assertEqual(rec["kinds"][-1][1], rec["kind"])

    def test_chiefdoms_dissolve(self):
        sim = Simulation(WORLD, seed=3, systems=default_systems())
        sim.run(7000)
        st = sim.state
        polity = st.tables["polity"]
        polity._summary(st)
        chiefs = [s for s in polity.alive_ids() if polity.chief[s]]
        while not chiefs and st.year < 9000:         # until one is alive (none may be at 7000)
            sim.run(st.year + 250)
            polity._summary(st)
            chiefs = [s for s in polity.alive_ids() if polity.chief[s]]
        self.assertTrue(chiefs)
        sid = chiefs[0]
        polity.cohesion[sid] = 0.01
        polity._fall_back(st)
        self.assertEqual(st.tables["states"][sid]["fate"], "dissolved")
        self.assertFalse((st.cells["state"] == sid).any())        # its villages govern themselves


class DecisionTests(unittest.TestCase):
    def test_strong_rulers_attack_weak_neighbours(self):
        ai = StateAI(DEFAULT, np.random.default_rng(0))
        weak = Neighbour(id=2, border=10, ratio=5.0, at_war=False, truce=False, allied=False,
                         their_wars=0, same_family=False, threat=0.2)
        sit = Situation(id=1, year=0, power=1e6, cohesion=0.8, aggression=1.0, wars=0, neighbours=[weak])
        attacks = sum(any(a == ("war", 2) for a in ai.decide(sit, 10)) for _ in range(200))
        self.assertGreater(attacks, 20)
        truce = Neighbour(**{**weak.__dict__, "truce": True, "restraint": 0.0})
        sit.neighbours = [truce]
        self.assertFalse(any(ai.decide(sit, 10) for _ in range(100)))     # a binding truce holds
        loose = Neighbour(**{**weak.__dict__, "truce": True, "restraint": 0.2})
        sit.neighbours = [loose]
        broken = sum(any(a == ("war", 2) for a in ai.decide(sit, 10)) for _ in range(200))
        self.assertLess(broken, attacks)                                   # a truce restrains


if __name__ == "__main__":
    unittest.main()

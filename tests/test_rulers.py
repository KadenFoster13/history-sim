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
                if rec["government"] in ("republic", "merchant republic", "theocracy"):
                    self.assertEqual(r["dynasty"], 0)           # chosen, not born to it
                    self.assertTrue(r["office"])

    def test_values_act_as_factors(self):
        sys_ = SIM.state.tables["rulers_system"]
        gov, sys_.gov = sys_.gov, None          # (governments weigh values; see GovernmentTests)
        self.addCleanup(setattr, sys_, "gov", gov)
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


class GovernmentTests(unittest.TestCase):
    def test_titles(self):
        from histsim.systems.government import title_of
        self.assertEqual(title_of("kingdom", "monarchy", "Ur"), "Kingdom of Ur")
        self.assertEqual(title_of("kingdom", "limited monarchy", "Ur"), "Kingdom of Ur")
        self.assertEqual(title_of("empire", "monarchy", "Ur"), "Ur Empire")
        self.assertEqual(title_of("empire", "republic", "Ur"), "Ur Republic")
        self.assertEqual(title_of("city-state", "merchant republic", "Ur"), "Republic of Ur")
        self.assertEqual(title_of("city-state", "theocracy", "Ur"), "Temple-state of Ur")
        self.assertEqual(title_of("kingdom", "confederation", "Ur"), "Ur Confederacy")
        self.assertEqual(title_of("empire", "confederation", "Ur", herders=True), "Ur Horde")
        self.assertEqual(title_of("chiefdom", None, "Ur"), "Chiefdom of Ur")

    def test_every_state_has_a_form(self):
        from histsim.systems.government import FORMS
        st = SIM.state
        polity = st.tables["polity"]
        for sid in polity.alive_ids():
            rec = polity.records[sid]
            self.assertIn(rec["government"], FORMS)
            self.assertEqual(rec["governments"][-1][1], rec["government"])
            if rec["kind"] == "chiefdom":
                self.assertIn(rec["government"], ("chieftainship", "confederation"))
        self.assertIn("gov_monarchy", st.stats)

    def test_a_king_falls_and_a_strongman_rises(self):
        st = SIM.state
        polity, gov, rulers = st.tables["polity"], st.tables["government"], st.tables["rulers_system"]
        named = [s for s in polity.alive_ids() if polity.records[s]["kind"] != "chiefdom"
                 and polity.records[s]["government"] in ("monarchy", "limited monarchy")]
        self.assertTrue(named)
        sid = named[0]
        house = int(rulers.house[sid])
        gov._set(st, polity, sid, "republic", why="the king is overthrown and a republic proclaimed")
        self.assertEqual(int(rulers.house[sid]), 0)
        self.assertIsNotNone(rulers.houses[house]["ended"])
        self.assertTrue(polity.records[sid]["title"].startswith("Republic of")
                        or polity.records[sid]["title"].endswith("Republic"))
        self.assertEqual(rulers.records[int(rulers.ruler[sid])]["office"], "magistrate")
        self.assertLess(rulers.factor("martial", [sid], 1.0)[0] - 1, abs(rulers.values[sid, 1] - 0.5) * 2 + 1e-9)
        gov._set(st, polity, sid, "monarchy", why="a strongman makes himself ruler")
        self.assertGreater(int(rulers.house[sid]), house)
        self.assertEqual(polity.records[sid]["governments"][-1][1], "monarchy")


if __name__ == "__main__":
    unittest.main()

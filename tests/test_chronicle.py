"""Checks for the chronicle (analysis/chronicle.py). Run: python -m unittest discover tests"""
import tempfile
import unittest

import worldgen

from histsim import Simulation, default_systems
from histsim.analysis.chronicle import Chronicle, chronicle_text
from histsim.record import RunReader, RunRecorder

WORLD = worldgen.generate_world(worldgen.WorldConfig(seed=22, width=400))


def record(years):
    tmp = tempfile.mkdtemp()
    sim = Simulation(WORLD, seed=3, systems=default_systems())
    rec = RunRecorder(tmp, sim, keyframe_every=500, chunk_years=500)
    sim.run(years)
    rec.close()
    return RunReader(tmp)


RUN = record(8000)       # to 2000 BCE: farmers, towns, states, rulers


class ChronicleTests(unittest.TestCase):
    def test_whole_history(self):
        text = chronicle_text(RUN, WORLD)
        self.assertTrue(text.startswith("# A chronicle of the world"))
        self.assertIn("## The Age of Foragers", text)
        self.assertIn("## The Age of the First Farmers", text)
        self.assertGreater(len(text.split()), 500)
        c = Chronicle(RUN, WORLD)
        ages = c.ages()
        self.assertEqual([y for y, _ in ages], sorted(y for y, _ in ages))
        # every event lands in some chapter, and regions are known for most
        regions = [c.region(e) for e in c.events]
        self.assertGreater(sum(1 for r in regions if r) / max(len(regions), 1), 0.8)

    def test_a_state_and_a_people(self):
        states = [s for s in RUN.tables()["states"][1:] if s and s["kind"] != "chiefdom"]
        if states:
            s = max(states, key=lambda s: s["peak_people"])
            text = chronicle_text(RUN, WORLD, state=s["name"])
            self.assertIn(s["title"], text)
            self.assertIn("Founded in", text)
        c = max((c for c in RUN.tables()["cultures"][1:] if c), key=lambda c: c["peak_population"])
        text = chronicle_text(RUN, WORLD, people=c["name"])
        self.assertIn(f"The {c['name']}", text)
        self.assertIn("No state called", chronicle_text(RUN, WORLD, state="Nowhere-at-all"))

    def test_a_short_run_and_a_span(self):
        run = record(60)
        text = chronicle_text(run, WORLD)
        self.assertIn("## The Age of Foragers", text)
        part = chronicle_text(RUN, WORLD, start=6000, end=6500)
        self.assertIn("4000 BCE", part)


if __name__ == "__main__":
    unittest.main()

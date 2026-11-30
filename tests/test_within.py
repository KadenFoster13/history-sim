"""Farming's compiled `_within` (cells within reach of a source, by latitude band and
wrapping east-west) against a brute-force check, cell by cell.
Run: python -m unittest discover tests"""
import types
import unittest

import numpy as np

from histsim.systems.farming import Farming


def brute(cos_lat, src, where, radius):
    h, w = src.shape
    reach = int(np.ceil(radius))
    near = np.zeros_like(src)
    for y, x in zip(*np.nonzero(where)):
        r0 = (y // 16) * 16
        cos = float(max(cos_lat[(r0 + min(r0 + 16, h)) // 2], 0.2))
        wide = min(int(np.ceil(radius / cos)), w // 2)
        for dy in range(-reach, reach + 1):
            yy = y + dy
            if not 0 <= yy < h:
                continue
            for dx in range(-wide, wide + 1):
                if (dy / radius) ** 2 + (dx * cos / radius) ** 2 <= 1 and src[yy, (x + dx) % w]:
                    near[y, x] = True
    return near


class WithinTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(1)
        for h, w in [(40, 60), (33, 17)]:
            me = types.SimpleNamespace(cos_lat=np.cos(np.radians(np.linspace(89, -89, h))))
            for radius in [1.0, 2.5, 6.3]:
                for dens in [0.005, 0.05]:
                    src = rng.random((h, w)) < dens
                    where = rng.random((h, w)) < 0.3
                    self.assertTrue(np.array_equal(Farming._within(me, src, where, radius) & where,
                                                   brute(me.cos_lat, src, where, radius)))


if __name__ == "__main__":
    unittest.main()

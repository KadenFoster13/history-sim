"""Checks on the settings file itself.
Run: python -m unittest discover tests"""
import ast
import inspect
import unittest

import histsim.config as C


class ConfigTests(unittest.TestCase):
    def test_no_setting_is_defined_twice(self):
        # A second definition silently replaces the first (0.10.2-0.10.14: the nomads'
        # migration_rate 0.03 was shadowed by the population's 0.08).
        tree = ast.parse(inspect.getsource(C.SimConfig))
        names = [n.target.id for n in ast.walk(tree) if isinstance(n, ast.AnnAssign)]
        dupes = sorted({n for n in names if names.count(n) > 1})
        self.assertEqual(dupes, [])


if __name__ == "__main__":
    unittest.main()

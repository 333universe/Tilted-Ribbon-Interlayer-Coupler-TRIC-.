"""
tests/test_cli.py
End-to-end verification test for the TRIC command-line tool.
"""

import os
import tempfile
import unittest
from tric.cli import run_cli


class TestTRICCLI(unittest.TestCase):

    def test_cli_end_to_end_solve_and_export(self):
        """Verify CLI parses arguments, solves tilt angle, and writes binary STL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_stl = os.path.join(tmpdir, "cli_coupler.stl")
            report = run_cli([
                "--radius", "12.0",
                "--gap", "9.0",
                "--offset", "2.0",
                "--width", "3.5",
                "--out", out_stl,
            ])

            self.assertTrue(os.path.exists(out_stl))
            self.assertGreaterEqual(report["performance"]["peak_capture_pct"], 95.0)
            self.assertGreater(report["cad_export"]["triangle_count"], 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)

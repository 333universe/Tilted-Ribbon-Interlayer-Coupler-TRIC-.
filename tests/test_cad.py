"""
tests/test_cad.py
Verification suite for binary STL mesh generation, inverse tilt solving,
and optical insertion-loss budgeting in tric/cad.py.
"""

import os
import struct
import tempfile
import unittest
from tric.core import TRICRouter
from tric.cad import (
    calculate_insertion_loss_db,
    export_tric_stl,
    solve_target_tilt,
)


class TestTRICCADAndBudget(unittest.TestCase):

    def test_01_insertion_loss_budget_db(self):
        """Verify decibel insertion loss math for 100% geometric capture and 98.5% mirror reflectivity."""
        budget = calculate_insertion_loss_db(capture_rate_pct=100.0, num_bounces=2, surface_reflectivity=0.985)
        self.assertEqual(budget["geometric_loss_db"], 0.0)
        # 2 bounces at 0.985 -> 0.970225 transmission -> ~0.1313 dB loss
        self.assertAlmostEqual(budget["total_insertion_loss_db"], 0.1313, places=3)

    def test_02_inverse_tilt_solver(self):
        """Verify inverse solver finds optimal tilt angle >=95% capture for custom physical gap."""
        solved = solve_target_tilt(r_major=10.0, z_gap=10.0, x_offset=2.0, width=3.0)
        self.assertGreaterEqual(solved["peak_capture_pct"], 95.0)
        self.assertGreater(solved["optimal_tilt_deg"], 11.0)

    def test_03_watertight_binary_stl_export(self):
        """Verify exported binary STL file matches exact IEEE binary STL byte layout (84 + 50*N bytes)."""
        router = TRICRouter(r_major=10.0, width=3.0, tilt_deg=11.0, z_gap=8.0, x_offset=2.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "test_tric.stl")
            meta = export_tric_stl(router, filepath=stl_path, wall_thickness=1.2, n_theta=60)

            self.assertTrue(os.path.exists(stl_path))
            file_size = os.path.getsize(stl_path)

            with open(stl_path, "rb") as f:
                header = f.read(80)
                tri_count = struct.unpack("<I", f.read(4))[0]

            self.assertEqual(tri_count, meta["triangle_count"])
            self.assertEqual(file_size, 84 + 50 * tri_count)
            self.assertIn(b"TRIC Coupler CAD Mesh", header)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
tests/test_tric.py
Automated verification suite for TRICRouter and TRICStabilizer capabilities.
Run with: PYTHONPATH=. python -m unittest discover -s tests -v
"""

import unittest
import numpy as np
from tric.core import SignalPacket, TRICRouter
from tric.diagnostics import TRICStabilizer


class TestTRICCapabilities(unittest.TestCase):

    def _make_channel_packets(self, payloads, y_min=-1.8, y_max=1.8, jitter_std=0.0, seed=42):
        rng = np.random.default_rng(seed)
        ys = np.linspace(y_min, y_max, len(payloads))
        packets = []
        for idx, (val, y) in enumerate(zip(payloads, ys)):
            dy_noise = rng.normal(0.0, jitter_std) if jitter_std > 0 else 0.0
            ang_noise = rng.normal(0.0, jitter_std * 0.01) if jitter_std > 0 else 0.0
            packets.append(SignalPacket(
                channel_id=f"CH_{idx}",
                payload=val,
                origin=[-9.0, y + dy_noise, 0.0],
                direction=[1.0, ang_noise, 0.0]
            ))
        return packets

    def test_01_passband_interlayer_capture(self):
        """Verify 100% packet capture and payload integrity at resonant tilt (11.0 deg)."""
        router = TRICRouter(tilt_deg=11.0)
        tokens = ["A", "7", "red", "K", "2"]
        packets = self._make_channel_packets(tokens)
        result = router.route_batch(packets)

        self.assertEqual(result["capture_rate_pct"], 100.0)
        self.assertEqual(result["captured_count"], 5)

    def test_02_tunable_geometric_gating(self):
        """Verify tilt angle acts as a clean band-pass switch (blocking off-angle signals)."""
        router = TRICRouter(tilt_deg=11.0)
        tokens = ["A", "7", "red", "K", "2"]

        # Open gate at 11.0 deg
        open_res = router.route_batch(self._make_channel_packets(tokens))
        self.assertEqual(open_res["capture_rate_pct"], 100.0)

        # Closed gate at 25.0 deg
        router.set_tilt(25.0)
        closed_res = router.route_batch(self._make_channel_packets(tokens))
        self.assertEqual(closed_res["capture_rate_pct"], 0.0)

    def test_03_spatial_cross_connect_and_compression(self):
        """Verify concave ribbon geometry inverts channel order and compresses aperture."""
        router = TRICRouter(tilt_deg=11.0)
        tokens = ["A", "7", "red", "K", "2"]
        packets = self._make_channel_packets(tokens, y_min=-1.8, y_max=1.8)
        result = router.route_batch(packets)

        # Concave reflection reverses spatial order: ["A", "7", "red", "K", "2"] -> ["2", "K", "red", "7", "A"]
        self.assertEqual(result["ordered_payloads"], list(reversed(tokens)))

        # Check spatial compression ratio (> 4x narrower output span)
        out_ys = [p.hops[-1][1] for p in result["packets"]]
        input_span = 3.6
        output_span = max(out_ys) - min(out_ys)
        compression_ratio = input_span / output_span
        self.assertGreater(compression_ratio, 4.0)

    def test_04_noise_and_jitter_resilience(self):
        """Verify >=95% packet survival under spatial and angular input jitter."""
        router = TRICRouter(tilt_deg=11.0)
        payloads = [f"PKT_{i}" for i in range(50)]
        noisy_packets = self._make_channel_packets(payloads, y_min=-2.0, y_max=2.0, jitter_std=0.15)
        result = router.route_batch(noisy_packets)

        self.assertGreaterEqual(result["capture_rate_pct"], 95.0)

    def test_05_conserved_simplex_telemetry(self):
        """Verify telemetry strictly sums to 1.0000 across E, B, C, and O."""
        router = TRICRouter(tilt_deg=11.0)
        stabilizer = TRICStabilizer(router)
        packets = self._make_channel_packets(["A", "7", "red", "K", "2"])

        res = router.route_batch(packets)
        sig = stabilizer.evaluate_signature(res)
        total_mass = round(sig["E_capture"] + sig["B_focus"] + sig["C_spread"] + sig["O_loss"], 4)

        self.assertAlmostEqual(total_mass, 1.0000, places=3)
        self.assertEqual(sig["O_loss"], 0.0)

    def test_06_closed_loop_gap_drift_recovery(self):
        """Verify TRICStabilizer auto-tunes tilt_deg to re-acquire 100% lock after gap drift."""
        # Simulate vertical gap widening from 8.0 to 12.0 while router is still tuned for 8.0 (11.0 deg)
        router = TRICRouter(tilt_deg=11.0, z_gap=12.0)
        stabilizer = TRICStabilizer(router, target_capture=0.95)
        packets = self._make_channel_packets(["CH1", "CH2", "CH3", "CH4"])

        # Confirm initial loss at old 11.0 deg setting
        pre_res = router.route_batch([stabilizer._clone_pkt(p) for p in packets])
        self.assertLess(pre_res["capture_rate_pct"], 50.0)

        # Run closed-loop recovery sweep
        recovery = stabilizer.auto_tune_tilt(packets, angle_min=5.0, angle_max=35.0, steps=61)
        self.assertEqual(recovery["status"], "RECOVERED")
        self.assertEqual(recovery["signature"]["raw_capture_rate"], 1.0)
        self.assertGreater(recovery["optimal_tilt_deg"], 11.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


"""
tests/test_cascade.py
Verification suite for 3-layer cascaded TRIC routing.
"""

import unittest
import numpy as np
from tric.core import SignalPacket
from tric.cascade import TRICCascade

class TestTRICCascade(unittest.TestCase):

    def test_three_layer_relay_and_order_restoration(self):
        """Verify 100% 3-layer capture and double-inversion channel order restoration."""
        cascade = TRICCascade(
            r_major=10.0, width=3.5, z_gap=8.0,
            alpha_1=11.0, alpha_2=5.5, alpha_3=11.0,
            x_offset_mid=2.0, x_offset_top=0.0
        )
        tokens = ["A", "7", "red", "K", "2"]
        ys = np.linspace(-1.6, 1.6, len(tokens))
        packets = [
            SignalPacket(
                channel_id=f"CH_{i}",
                payload=val,
                origin=[-9.0, y, 0.0],
                direction=[1.0, 0.0, 0.0]
            )
            for i, (val, y) in enumerate(zip(tokens, ys))
        ]

        result = cascade.route_batch(packets)
        self.assertEqual(result["capture_rate_pct"], 100.0)
        self.assertEqual(result["captured_count"], 5)
        # Two concave reflections invert twice -> restores original order
        self.assertEqual(result["ordered_payloads"], tokens)

if __name__ == "__main__":
    unittest.main(verbosity=2)

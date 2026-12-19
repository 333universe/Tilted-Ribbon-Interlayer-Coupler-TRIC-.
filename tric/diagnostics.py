"""
tric/diagnostics.py
Conserved Ray-Bundle Telemetry & Closed-Loop Tilt Stabilizer
Adapted from 3-1-Topological-Holon's conserved state monitor.
"""

from typing import Any, Dict, List
import numpy as np
from .core import SignalPacket, TRICRouter


class TRICStabilizer:
    """
    Monitors routed packet batches using a conserved 4-part normalized signature:
      E: Captured signal fraction
      B: Spatial aperture balance (1 - normalized beam spread)
      C: Cross-connect inversion / compression index
      O: Escaped / lost ray fraction
    Strictly satisfies E + B + C + O = 1.0000.
    """

    def __init__(self, router: TRICRouter, target_capture: float = 0.90):
        self.router = router
        self.target_capture = target_capture

    def evaluate_signature(self, batch_result: Dict[str, Any]) -> Dict[str, float]:
        """Computes conserved (E, B, C, O) telemetry from a TRICRouter batch."""
        packets: List[SignalPacket] = batch_result["packets"]
        total = max(1, len(packets))
        captured = [p for p in packets if p.captured]

        raw_E = len(captured) / total
        raw_O = 1.0 - raw_E

        if len(captured) >= 2:
            in_ys = [p.hops[0][1] for p in captured]
            out_ys = [p.hops[-1][1] for p in captured]
            in_span = max(in_ys) - min(in_ys)
            out_span = max(out_ys) - min(out_ys)
            compression = min(1.0, out_span / max(in_span, 1e-6))
            raw_B = 1.0 - compression  # High when beam focuses tightly
            raw_C = compression        # High when wide channel separation is preserved
        else:
            raw_B = 0.0
            raw_C = 0.0

        # Normalize onto the conserved 1.0000 simplex
        norm = raw_E + raw_B + raw_C + raw_O
        return {
            "E_capture": round(raw_E / norm, 4),
            "B_focus": round(raw_B / norm, 4),
            "C_spread": round(raw_C / norm, 4),
            "O_loss": round(raw_O / norm, 4),
            "raw_capture_rate": round(raw_E, 4),
        }

    def auto_tune_tilt(self, packets: List[SignalPacket],
                       angle_min: float = 5.0, angle_max: float = 35.0, steps: int = 61) -> Dict[str, Any]:
        """
        Closed-loop recovery (analogous to Mode A stabilization):
        If capture drops below target_capture, sweeps tilt angles to lock onto
        the optimal resonant angle for the drifted input beam.
        """
        initial_res = self.router.route_batch([self._clone_pkt(p) for p in packets])
        initial_sig = self.evaluate_signature(initial_res)

        if initial_sig["raw_capture_rate"] >= self.target_capture:
            return {
                "status": "LOCKED",
                "optimal_tilt_deg": self.router.tilt_deg,
                "signature": initial_sig,
            }

        best_angle = self.router.tilt_deg
        best_rate = initial_sig["raw_capture_rate"]
        best_sig = initial_sig

        for angle in np.linspace(angle_min, angle_max, steps):
            self.router.set_tilt(float(angle))
            res = self.router.route_batch([self._clone_pkt(p) for p in packets])
            sig = self.evaluate_signature(res)
            if sig["raw_capture_rate"] > best_rate:
                best_rate = sig["raw_capture_rate"]
                best_angle = float(angle)
                best_sig = sig

        self.router.set_tilt(best_angle)
        return {
            "status": "RECOVERED" if best_rate >= self.target_capture else "DEGRADED",
            "optimal_tilt_deg": round(best_angle, 2),
            "signature": best_sig,
        }

    @staticmethod
    def _clone_pkt(pkt: SignalPacket) -> SignalPacket:
        return SignalPacket(
            channel_id=pkt.channel_id,
            payload=pkt.payload,
            origin=pkt.origin.copy(),
            direction=pkt.direction.copy(),
        )

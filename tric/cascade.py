"""
tric/cascade.py
Cascaded Multi-Stage TRIC Relay (Layer 1 -> Layer 2 -> Layer 3)
Supports multi-hop vertical transport and double-inversion channel restoration.
"""

from typing import Any, Dict, List
import numpy as np
from .core import RibbonSurface, SignalPacket

class TRICCascade:
    """
    Three-layer vertical optical/geometric relay:
      - Stage 1 (Z = 0): Launches horizontal beam upward (+Z) at tilt alpha_1
      - Stage 2 (Z = z_gap): Reflects ascending beam across cavity at tilt alpha_2
      - Stage 3 (Z = 2*z_gap): Catches ascending beam and collimates onto output plane
    """

    def __init__(self, r_major: float = 10.0, width: float = 3.5, z_gap: float = 8.0,
                 alpha_1: float = 11.0, alpha_2: float = 0.0, alpha_3: float = 11.0,
                 x_offset_mid: float = 2.0, x_offset_top: float = 0.0):
        self.r_major = r_major
        self.width = width
        self.z_gap = z_gap

        self.layer_1 = RibbonSurface(
            r_major=r_major, width=width, tilt_deg=alpha_1,
            z_center=0.0, x_offset=0.0, is_upper=False
        )
        # Vertical-wall relay at mid-plane preserves upward Z momentum while reversing X
        self.layer_2 = RibbonSurface(
            r_major=r_major, width=width, tilt_deg=alpha_2,
            z_center=z_gap, x_offset=x_offset_mid, is_upper=True
        )
        self.layer_3 = RibbonSurface(
            r_major=r_major, width=width, tilt_deg=alpha_3,
            z_center=2.0 * z_gap, x_offset=x_offset_top, is_upper=True
        )

    def route_packet(self, packet: SignalPacket, exit_propagation: float = 8.0) -> SignalPacket:
        """Traces a packet across all three vertical ribbon stages."""
        p1, d1 = self.layer_1.intersect(packet.origin, packet.direction)
        if p1 is None:
            packet.captured = False
            return packet

        p2, d2 = self.layer_2.intersect(p1, d1)
        if p2 is None:
            packet.hops.append(p1)
            packet.captured = False
            return packet

        p3, d3 = self.layer_3.intersect(p2, d2)
        if p3 is None:
            packet.hops.extend([p1, p2])
            packet.captured = False
            return packet

        p_exit = p3 + d3 * exit_propagation
        packet.hops.extend([p1, p2, p3, p_exit])
        packet.total_path_length = float(
            np.linalg.norm(p1 - packet.origin)
            + np.linalg.norm(p2 - p1)
            + np.linalg.norm(p3 - p2)
            + exit_propagation
        )
        packet.captured = True
        return packet

    def route_batch(self, packets: List[SignalPacket], exit_propagation: float = 8.0) -> Dict[str, Any]:
        """Routes a batch through the 3-layer cascade and returns order & capture telemetry."""
        routed = [self.route_packet(pkt, exit_propagation) for pkt in packets]
        captured = [p for p in routed if p.captured]
        capture_rate = (len(captured) / len(routed)) * 100.0 if routed else 0.0

        sorted_out = sorted(captured, key=lambda p: p.hops[-1][1])
        return {
            "capture_rate_pct": capture_rate,
            "captured_count": len(captured),
            "total_count": len(routed),
            "ordered_payloads": [p.payload for p in sorted_out],
            "packets": routed,
        }

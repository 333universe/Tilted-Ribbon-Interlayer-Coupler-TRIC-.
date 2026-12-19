"""
tric/core.py
TRIC (Tilted-Ribbon Interlayer Coupler) - Software Geometric Routing Engine
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class SignalPacket:
    """Represents a data payload carried along a 3D geometric ray."""
    channel_id: str
    payload: Any
    origin: np.ndarray
    direction: np.ndarray
    hops: List[np.ndarray] = field(default_factory=list)
    total_path_length: float = 0.0
    captured: bool = False

    def __post_init__(self):
        self.origin = np.asarray(self.origin, dtype=float)
        d = np.asarray(self.direction, dtype=float)
        self.direction = d / np.linalg.norm(d)
        if not self.hops:
            self.hops = [self.origin.copy()]


@dataclass
class RibbonSurface:
    """Analytic conical-frustum model of a single tilted reflective ribbon."""
    r_major: float = 10.0
    width: float = 3.0
    tilt_deg: float = 11.0
    z_center: float = 0.0
    x_offset: float = 0.0
    is_upper: bool = False

    def intersect(self, origin: np.ndarray, direction: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Solves exact analytic ray-surface intersection and returns
        (world_hit_point, reflected_unit_vector).
        """
        alpha = np.radians(self.tilt_deg)
        sin_a, cos_a = np.sin(alpha), np.cos(alpha)
        tan_a = np.tan(alpha)

        ox = origin[0] - self.x_offset
        oy = origin[1]
        oz = origin[2] - self.z_center
        dx, dy, dz = direction

        A = dx**2 + dy**2 - (dz * tan_a)**2
        B = 2.0 * (ox * dx + oy * dy + (self.r_major - oz * tan_a) * dz * tan_a)
        C = ox**2 + oy**2 - (self.r_major - oz * tan_a)**2

        disc = B**2 - 4.0 * A * C
        if disc < 0.0 or abs(A) < 1e-12:
            return None, None

        sqrt_disc = np.sqrt(disc)
        t_candidates = sorted([
            t for t in [(-B - sqrt_disc) / (2.0 * A), (-B + sqrt_disc) / (2.0 * A)]
            if t > 1e-4
        ])

        z_half = (self.width / 2.0) * cos_a
        nz_sign = -1.0 if self.is_upper else 1.0

        for t in t_candidates:
            hx = ox + t * dx
            hy = oy + t * dy
            hz = oz + t * dz

            if abs(hz) <= z_half:
                theta = np.arctan2(hy, hx)
                n = np.array([-cos_a * np.cos(theta), -cos_a * np.sin(theta), nz_sign * sin_a])
                n /= np.linalg.norm(n)

                if np.dot(direction, n) > 0.0:
                    n = -n

                ref_dir = direction - 2.0 * np.dot(direction, n) * n
                ref_dir /= np.linalg.norm(ref_dir)
                hit_world = np.array([hx + self.x_offset, hy, hz + self.z_center])
                return hit_world, ref_dir

        return None, None


class TRICRouter:
    """
    Two-layer geometric signal router using coupled tilted ribbons.
    Supports tunable angular gating, spatial cross-connect inversion,
    and drift-tolerant packet delivery.
    """
    def __init__(self, r_major: float = 10.0, width: float = 3.0,
                 tilt_deg: float = 11.0, z_gap: float = 8.0, x_offset: float = 2.0):
        self.r_major = r_major
        self.width = width
        self.tilt_deg = tilt_deg
        self.z_gap = z_gap
        self.x_offset = x_offset
        self._build_layers()

    def _build_layers(self):
        self.lower = RibbonSurface(
            r_major=self.r_major, width=self.width, tilt_deg=self.tilt_deg,
            z_center=0.0, x_offset=0.0, is_upper=False
        )
        self.upper = RibbonSurface(
            r_major=self.r_major, width=self.width, tilt_deg=self.tilt_deg,
            z_center=self.z_gap, x_offset=self.x_offset, is_upper=True
        )

    def set_tilt(self, tilt_deg: float):
        """Dynamically tunes the geometric gate angle."""
        self.tilt_deg = tilt_deg
        self._build_layers()

    def route_packet(self, packet: SignalPacket, exit_propagation: float = 8.0) -> SignalPacket:
        """Routes a single SignalPacket from Layer 1 to Layer 2."""
        p1, d1 = self.lower.intersect(packet.origin, packet.direction)
        if p1 is None:
            packet.captured = False
            return packet

        packet.hops.append(p1)
        packet.total_path_length += float(np.linalg.norm(p1 - packet.origin))

        p2, d2 = self.upper.intersect(p1, d1)
        if p2 is None:
            packet.captured = False
            return packet

        p_exit = p2 + d2 * exit_propagation
        packet.hops.extend([p2, p_exit])
        packet.total_path_length += float(np.linalg.norm(p2 - p1) + exit_propagation)
        packet.captured = True
        return packet

    def route_batch(self, packets: List[SignalPacket], exit_propagation: float = 8.0) -> Dict[str, Any]:
        """Routes a batch of packets and returns quantitative telemetry."""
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


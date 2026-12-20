"""
tric/cad.py
Watertight 3D-Printable Binary STL Exporter & Optical Insertion-Loss Budgeter
Converts analytic RibbonSurface and TRICRouter models into solid CAD meshes
for 3D printing (TPP micro-optics or tabletop resin/FDM prototypes).
"""

import struct
from typing import Dict, List, Optional, Tuple
import numpy as np
from .core import RibbonSurface, SignalPacket, TRICRouter


def calculate_insertion_loss_db(
    capture_rate_pct: float,
    num_bounces: int = 2,
    surface_reflectivity: float = 0.985,
) -> Dict[str, float]:
    """
    Computes realistic optical link budget in decibels (dB) combining
    geometric ray-capture efficiency and metallic mirror surface reflectivity.

    Default reflectivity 0.985 corresponds to sputtered gold/silver at 1550 nm.
    """
    geom_eff = np.clip(capture_rate_pct / 100.0, 1e-9, 1.0)
    refl_eff = np.clip(surface_reflectivity, 1e-9, 1.0) ** num_bounces
    total_transmission = geom_eff * refl_eff

    geometric_loss_db = -10.0 * np.log10(geom_eff)
    reflection_loss_db = -10.0 * np.log10(refl_eff)
    total_loss_db = -10.0 * np.log10(total_transmission)

    return {
        "total_transmission_pct": round(float(total_transmission * 100.0), 3),
        "geometric_loss_db": round(float(geometric_loss_db), 4),
        "reflection_loss_db": round(float(reflection_loss_db), 4),
        "total_insertion_loss_db": round(float(total_loss_db), 4),
    }


def solve_target_tilt(
    r_major: float,
    z_gap: float,
    x_offset: float = 2.0,
    width: float = 3.0,
    angle_min: float = 2.0,
    angle_max: float = 45.0,
    steps: int = 431,
) -> Dict[str, float]:
    """
    Inverse geometry solver: given physical millimeter or micrometer dimensions
    (r_major, z_gap, x_offset), solves for the optimal cant angle alpha* that
    maximizes interlayer ray capture.
    """
    y_spread = np.linspace(-0.22 * r_major, 0.22 * r_major, 40)
    origins = np.column_stack([
        np.full(40, -r_major + 0.1 * r_major),
        y_spread,
        np.zeros(40),
    ])
    dirs = np.column_stack([
        np.ones(40),
        y_spread * 0.003,
        np.zeros(40),
    ])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    best_alpha = angle_min
    best_eff = -1.0
    router = TRICRouter(
        r_major=r_major, width=width, tilt_deg=angle_min,
        z_gap=z_gap, x_offset=x_offset
    )

    for alpha in np.linspace(angle_min, angle_max, steps):
        router.set_tilt(float(alpha))
        pkts = [
            SignalPacket(channel_id=f"S_{i}", payload=i, origin=origins[i], direction=dirs[i])
            for i in range(40)
        ]
        res = router.route_batch(pkts)
        if res["capture_rate_pct"] > best_eff:
            best_eff = res["capture_rate_pct"]
            best_alpha = float(alpha)

    return {
        "optimal_tilt_deg": round(best_alpha, 2),
        "peak_capture_pct": round(best_eff, 2),
    }


def _ribbon_to_solid_triangles(
    ribbon: RibbonSurface,
    wall_thickness: float = 1.2,
    n_theta: int = 180,
) -> np.ndarray:
    """
    Extrudes an analytic RibbonSurface radially outward by `wall_thickness`
    into a closed, watertight 3D manifold triangle mesh (N, 3, 3).
    """
    alpha = np.radians(ribbon.tilt_deg)
    sin_a, cos_a = np.sin(alpha), np.cos(alpha)
    nz_sign = -1.0 if ribbon.is_upper else 1.0

    # Parametric cross-section profile (4 corners around the ribbon wall):
    # Inner optical face sits at exact analytic radius; outer structural wall is offset by +wall_thickness.
    w_bot, w_top = -ribbon.width / 2.0, ribbon.width / 2.0
    r_in_bot = ribbon.r_major - nz_sign * w_bot * sin_a
    r_in_top = ribbon.r_major - nz_sign * w_top * sin_a
    z_bot = ribbon.z_center + w_bot * cos_a
    z_top = ribbon.z_center + w_top * cos_a

    # 4 cross-section vertices ordered counter-clockwise in (R, Z) plane
    profile_rz = np.array([
        [r_in_bot, z_bot],                      # 0: inner-bottom (optical face)
        [r_in_bot + wall_thickness, z_bot],     # 1: outer-bottom
        [r_in_top + wall_thickness, z_top],     # 2: outer-top
        [r_in_top, z_top],                      # 3: inner-top (optical face)
    ])

    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Ring vertices: shape (n_theta, 4, 3)
    verts = np.zeros((n_theta, 4, 3), dtype=np.float64)
    for k in range(4):
        r_k, z_k = profile_rz[k]
        verts[:, k, 0] = ribbon.x_offset + r_k * cos_t
        verts[:, k, 1] = r_k * sin_t
        verts[:, k, 2] = z_k

    triangles: List[np.ndarray] = []
    for i in range(n_theta):
        i_next = (i + 1) % n_theta
        for k in range(4):
            k_next = (k + 1) % 4
            v00 = verts[i, k]
            v10 = verts[i_next, k]
            v11 = verts[i_next, k_next]
            v01 = verts[i, k_next]

            # Outward-winding quad split into 2 triangles
            triangles.append(np.array([v00, v10, v11]))
            triangles.append(np.array([v00, v11, v01]))

    return np.array(triangles, dtype=np.float32)


def _strut_triangles(
    p_start: np.ndarray,
    p_end: np.ndarray,
    strut_radius: float = 0.6,
    n_sides: int = 16,
) -> np.ndarray:
    """Generates a closed cylindrical support post connecting p_start to p_end."""
    axis = p_end - p_start
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return np.zeros((0, 3, 3), dtype=np.float32)
    u = axis / length

    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v1 = np.cross(u, ref)
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)

    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    bot_ring = np.array([
        p_start + strut_radius * (np.cos(a) * v1 + np.sin(a) * v2) for a in angles
    ])
    top_ring = np.array([
        p_end + strut_radius * (np.cos(a) * v1 + np.sin(a) * v2) for a in angles
    ])

    tris: List[np.ndarray] = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        # Side wall
        tris.append(np.array([bot_ring[i], bot_ring[j], top_ring[j]]))
        tris.append(np.array([bot_ring[i], top_ring[j], top_ring[i]]))
        # Bottom and top endcaps
        tris.append(np.array([p_start, bot_ring[j], bot_ring[i]]))
        tris.append(np.array([p_end, top_ring[i], top_ring[j]]))

    return np.array(tris, dtype=np.float32)


def write_binary_stl(filepath: str, triangles: np.ndarray, header_text: str = "TRIC Coupler CAD Mesh") -> str:
    """Writes an (N, 3, 3) float32 triangle array to a standard binary STL file."""
    num_tris = len(triangles)
    header_bytes = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\0")

    with open(filepath, "wb") as f:
        f.write(header_bytes)
        f.write(struct.pack("<I", num_tris))
        for tri in triangles:
            v0, v1, v2 = tri[0], tri[1], tri[2]
            normal = np.cross(v1 - v0, v2 - v0)
            norm_len = np.linalg.norm(normal)
            if norm_len > 1e-12:
                normal = normal / norm_len
            else:
                normal = np.zeros(3, dtype=np.float32)

            f.write(struct.pack("<3f", *normal))
            f.write(struct.pack("<3f", *v0))
            f.write(struct.pack("<3f", *v1))
            f.write(struct.pack("<3f", *v2))
            f.write(struct.pack("<H", 0))

    return filepath


def export_tric_stl(
    router: TRICRouter,
    filepath: str = "tric_coupler.stl",
    wall_thickness: float = 1.2,
    n_theta: int = 180,
    include_support_struts: bool = True,
) -> Dict[str, object]:
    """
    Exports a complete 3D-printable binary STL assembly of the TRIC two-layer
    coupler, including optional side support posts outside the optical beam path.
    """
    lower_tris = _ribbon_to_solid_triangles(router.lower, wall_thickness=wall_thickness, n_theta=n_theta)
    upper_tris = _ribbon_to_solid_triangles(router.upper, wall_thickness=wall_thickness, n_theta=n_theta)
    all_parts = [lower_tris, upper_tris]

    if include_support_struts:
        # Place 2 structural posts at +/-90 deg (top/bottom of Y-axis) well clear of the X-axis beamline
        r_post = router.r_major + wall_thickness * 0.5
        for y_sign in (-1.0, 1.0):
            p_bot = np.array([0.0, y_sign * r_post, 0.0])
            p_top = np.array([router.x_offset, y_sign * r_post, router.z_gap])
            all_parts.append(_strut_triangles(p_bot, p_top, strut_radius=wall_thickness * 0.45))

    combined = np.concatenate(all_parts, axis=0)
    write_binary_stl(filepath, combined)

    return {
        "filepath": filepath,
        "triangle_count": int(len(combined)),
        "wall_thickness": wall_thickness,
        "tilt_deg": router.tilt_deg,
        "z_gap": router.z_gap,
        "x_offset": router.x_offset,
    }

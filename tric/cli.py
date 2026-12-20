"""
tric/cli.py
Command-Line Interface for TRIC (Tilted-Ribbon Interlayer Coupler)
Solves optimal tilt geometry, evaluates optical insertion loss & alignment
tolerance, and exports a watertight 3D-printable binary STL mesh.
"""

import argparse
import json
import os
import numpy as np
from .core import SignalPacket, TRICRouter
from .cad import calculate_insertion_loss_db, export_tric_stl, solve_target_tilt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tric.cli",
        description="TRIC: Parametric Tilted-Ribbon Interlayer Coupler Solver & STL Exporter",
    )
    parser.add_argument("--radius", type=float, default=10.0, help="Major ring radius (mm or um)")
    parser.add_argument("--width", type=float, default=3.0, help="Ribbon band width (same units)")
    parser.add_argument("--gap", type=float, default=8.0, help="Vertical interlayer gap Δz")
    parser.add_argument("--offset", type=float, default=2.0, help="Lateral layer shift Δx")
    parser.add_argument("--wall", type=float, default=1.2, help="3D-printable wall thickness")
    parser.add_argument(
        "--reflectivity", type=float, default=0.985,
        help="Mirror surface reflectivity [0..1] (default: 0.985 for gold/silver)"
    )
    parser.add_argument(
        "--no-struts", action="store_true",
        help="Omit side support posts (export disconnected upper/lower rings)"
    )
    parser.add_argument(
        "--out", type=str, default="results/tric_coupler.stl",
        help="Output binary STL filepath (default: results/tric_coupler.stl)"
    )
    return parser


def run_cli(argv=None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)

    # 1. Solve optimal cant angle for the requested physical dimensions
    solved = solve_target_tilt(
        r_major=args.radius,
        z_gap=args.gap,
        x_offset=args.offset,
        width=args.width,
    )
    opt_alpha = solved["optimal_tilt_deg"]

    # 2. Build router at optimal angle and evaluate insertion loss budget
    router = TRICRouter(
        r_major=args.radius,
        width=args.width,
        tilt_deg=opt_alpha,
        z_gap=args.gap,
        x_offset=args.offset,
    )
    budget = calculate_insertion_loss_db(
        capture_rate_pct=solved["peak_capture_pct"],
        num_bounces=2,
        surface_reflectivity=args.reflectivity,
    )

    # 3. Ensure output directory exists and export watertight binary STL
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    stl_meta = export_tric_stl(
        router=router,
        filepath=args.out,
        wall_thickness=args.wall,
        include_support_struts=not args.no_struts,
    )

    report = {
        "geometry": {
            "r_major": args.radius,
            "width": args.width,
            "z_gap": args.gap,
            "x_offset": args.offset,
            "wall_thickness": args.wall,
            "solved_tilt_deg": opt_alpha,
        },
        "performance": {
            "peak_capture_pct": solved["peak_capture_pct"],
            **budget,
        },
        "cad_export": stl_meta,
    }

    print("=== TRIC COUPLER ENGINEERING REPORT ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_cli()

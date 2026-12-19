# TRIC: Tilted-Ribbon Interlayer Coupler

An analytic 3D ray-tracing simulation and software geometric routing engine modeled on coupled, inward-tilted toroidal reflective ribbons.

## Overview

TRIC models two vertically offset circular reflective bands tilted at a cant angle ($\alpha$). Incoming signal rays reflect off the lower concave tilted ribbon across a vertical gap ($\Delta z$) and are captured and collimated onto the upper layer. In software, this deterministic 3D reflection geometry functions as a tunable band-pass gate, spatial cross-connect inverter, and drift-tolerant packet router.

## Repository Structure

- `tric/core.py` — Exact analytic ray-cone intersection solver (`RibbonSurface`) and 2-layer packet router (`TRICRouter`).
- `tests/test_tric.py` — Unit tests verifying pass-band capture, off-angle gating, spatial inversion/compression, and jitter resilience.
- `notebooks/TRIC.ipynb` — Google Colab notebook for tilt-angle sweeps, lateral misalignment audits, and 3D trajectory plotting.

## Verified Simulation Benchmarks

Default Geometry: Major Radius $R = 10.0$, Ribbon Width $W = 3.0$, Vertical Gap $\Delta z = 8.0$, Lateral Offset $\Delta x = 2.0$.

| Metric | Verified Result | Notes |
| :--- | :--- | :--- |
| **Resonant Tilt Angle ($\alpha^*$)** | `11.00°` | Peak interlayer capture efficiency (`100.0%`) |
| **Angular Tolerance Window** | `3.50°` | Continuous range maintaining $\ge 80\%$ ray capture |
| **Lateral Alignment Window** | `7.00 units` | Lateral shift ($\Delta x$) range maintaining $\ge 80\%$ capture |
| **4-Channel Spatial Compression** | `> 6.4x` | Input span `[-1.80, +1.80]` focuses to `[+0.28, -0.28]` |
| **Channel Ordering Transform** | Exact Inversion | Concave reflection reverses channel order (`[A,7,red,K,2]` $\rightarrow$ `[2,K,red,7,A]`) |

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run automated verification suite
PYTHONPATH=. python -m unittest discover -s tests -v

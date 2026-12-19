# TRIC Cell 3: Fair Flat-Mirror Baseline Audit + 3-Ribbon Relay (Un-Inversion Test)

def run_fair_audit_and_3ribbon_relay():
    R_MAJ, WIDTH, Z_GAP = 10.0, 3.0, 8.0
    OPT_ALPHA = 11.0
    n_rays = 100

    # Exact optimal bounce angle for a flat mirror crossing Z_GAP=8.0 over span ~18.0:
    # tan(2 * alpha_flat) = Z_GAP / (2*R_MAJ - 2.0)  => alpha_flat = 0.5 * arctan(8 / 18)
    alpha_flat_opt = np.degrees(0.5 * np.arctan2(Z_GAP, 2 * R_MAJ - 2.0))

    y_spread = np.linspace(-2.2, 2.2, n_rays)
    origins = np.column_stack([np.full(n_rays, -R_MAJ + 1.0), y_spread, np.zeros(n_rays)])
    dirs = np.column_stack([np.ones(n_rays), y_spread * 0.04, np.zeros(n_rays)])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    # 1. Fair Lateral Misalignment Sweep
    x_offsets = np.linspace(-3.0, 6.0, 46)
    tric_effs, flat_effs = [], []

    for x_off in x_offsets:
        tric_hits, flat_hits = 0, 0
        for i in range(n_rays):
            # TRIC
            p1, d1 = intersect_tilted_ribbon(origins[i], dirs[i], R_MAJ, WIDTH, OPT_ALPHA, 0.0, 0.0, False)
            if p1 is not None:
                p2, _ = intersect_tilted_ribbon(p1, d1, R_MAJ, WIDTH, OPT_ALPHA, Z_GAP, x_off, True)
                if p2 is not None:
                    tric_hits += 1

            # Properly Aimed Flat Mirror Baseline
            fp1, fd1 = intersect_flat_mirror(origins[i], dirs[i], WIDTH, alpha_flat_opt, 0.0, R_MAJ)
            if fp1 is not None:
                fp2, _ = intersect_flat_mirror(fp1, fd1, WIDTH, alpha_flat_opt, Z_GAP, -R_MAJ + x_off)
                if fp2 is not None:
                    flat_hits += 1

        tric_effs.append((tric_hits / n_rays) * 100.0)
        flat_effs.append((flat_hits / n_rays) * 100.0)

    dx_step = x_offsets[1] - x_offsets[0]
    tric_tol = np.sum(np.array(tric_effs) >= 80.0) * dx_step
    flat_tol = np.sum(np.array(flat_effs) >= 80.0) * dx_step

    # 2. 3-Ribbon Relay Test (Layer 1 -> Layer 2 -> Layer 3)
    # Layer 1 at Z=0 (tilted up), Layer 2 at Z=8 (tilted down), Layer 3 at Z=16 (tilted up)
    channels = [
        {"name": "CH1", "y0": -1.8, "color": "#e63946"},
        {"name": "CH2", "y0": -0.6, "color": "#f4a261"},
        {"name": "CH3", "y0":  0.6, "color": "#2a9d8f"},
        {"name": "CH4", "y0":  1.8, "color": "#264653"},
    ]

    print("=== FAIR BASELINE AUDIT & 3-RIBBON RELAY ===")
    print(f"Optimal Flat Mirror Angle          : {alpha_flat_opt:.2f} deg")
    print(f"TRIC >=80% Lateral Window          : {tric_tol:.2f} units")
    print(f"Fair Flat Mirror >=80% Window      : {flat_tol:.2f} units")
    print("\n3-Ribbon Relay Channel Tracking (Y-Coordinates):")

    fig = plt.figure(figsize=(14, 5.5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(x_offsets, tric_effs, label=f'TRIC Curved Ribbon ({tric_tol:.2f} units)', color='#0077b6', linewidth=2.5)
    ax1.plot(x_offsets, flat_effs, label=f'Fair Flat Mirror ({flat_tol:.2f} units)', color='#6c757d', linestyle='--', linewidth=2.0)
    ax1.axhline(80, color='#d62828', linestyle=':', alpha=0.7)
    ax1.set_title("Fair Audit: Lateral Alignment Window (TRIC vs. Aimed Flat Mirror)", fontweight='bold')
    ax1.set_xlabel("Lateral Shift ΔX")
    ax1.set_ylabel("Capture Efficiency (%)")
    ax1.set_ylim(-5, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    for z_c, x_c, col in [(0.0, 0.0, '#48cae4'), (Z_GAP, 2.0, '#90e0ef'), (2 * Z_GAP, 0.0, '#48cae4')]:
        Xm, Ym, Zm = build_ribbon_mesh(R_MAJ, WIDTH, OPT_ALPHA, z_center=z_c, x_offset=x_c)
        ax2.plot_surface(Xm, Ym, Zm, color=col, alpha=0.25, edgecolor='none')

    for ch in channels:
        o = np.array([-R_MAJ + 1.0, ch["y0"], 0.0])
        d = np.array([1.0, 0.0, 0.0])
        p1, d1 = intersect_tilted_ribbon(o, d, R_MAJ, WIDTH, OPT_ALPHA, 0.0, 0.0, False)
        p2, d2 = intersect_tilted_ribbon(p1, d1, R_MAJ, WIDTH, OPT_ALPHA, Z_GAP, 2.0, True) if p1 is not None else (None, None)
        # Bounce 3: From Layer 2 back across to Layer 3 (at Z = 2*Z_GAP)
        p3, d3 = intersect_tilted_ribbon(p2, d2, R_MAJ, WIDTH, OPT_ALPHA, 2 * Z_GAP, 0.0, False) if p2 is not None else (None, None)

        pts = [p for p in [o, p1, p2, p3] if p is not None]
        if p3 is not None:
            pts.append(p3 + d3 * 6.0)
            print(f"  {ch['name']} | In Y: {o[1]:+.2f} -> L2 Y: {p2[1]:+.2f} -> L3 Exit Y: {pts[-1][1]:+.2f} (Captured!)")
        else:
            print(f"  {ch['name']} | In Y: {o[1]:+.2f} -> Escaped before Layer 3")

        arr = np.array(pts)
        ax2.plot(arr[:, 0], arr[:, 1], arr[:, 2], color=ch["color"], linewidth=2.2, label=ch["name"])

    ax2.set_title("3-Ribbon Multi-Layer Relay Trajectory", fontweight='bold')
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.legend()

    plt.tight_layout()
    plt.show()

run_fair_audit_and_3ribbon_relay()

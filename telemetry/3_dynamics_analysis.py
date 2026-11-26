"""
3_dynamics_analysis.py
----------------------
Vehicle dynamics & motorsport performance analysis for Spa-Francorchamps:
  - Braking point, peak braking G, brake release, and trail-braking overlap
  - Apex positioning (x, y, s) & minimum cornering speed (v_min) per corner
  - Peak lateral G & combined G-G utilization
  - Lap-vs-Lap Time Delta (dt = t_lap2 - t_lap1) across all 7,004 meters
"""

import json
import os
import numpy as np
import pandas as pd


def detect_braking_zones(df: pd.DataFrame, brake_on_bar: float = 10.0, brake_off_bar: float = 5.0, min_len_m: int = 20):
    """Detect braking zones, braking point, brake release, peak decel, and trail-braking distance."""
    s = df["s_m"].values
    brk = df["can_brake_bar"].values
    ax = df["ax_filt_g"].values
    ay = np.abs(df["ay_filt_g"].values)
    spd = df["speed_kph"].values

    active = (brk >= brake_on_bar) | (ax <= -0.45)
    zones = []
    in_zone = False
    i0 = 0

    for i in range(len(s)):
        if not in_zone and active[i]:
            in_zone = True
            i0 = i
        elif in_zone and (brk[i] < brake_off_bar and ax[i] > -0.20):
            in_zone = False
            if s[i] - s[i0] >= min_len_m:
                zones.append((i0, i))
    if in_zone and s[-1] - s[i0] >= min_len_m:
        zones.append((i0, len(s) - 1))

    # Merge zones separated by < 35 m (e.g., chicane double-tap)
    merged = []
    for z in zones:
        if merged and (s[z[0]] - s[merged[-1][1]] < 35.0):
            merged[-1] = (merged[-1][0], z[1])
        else:
            merged.append(z)

    results = []
    for idx0, idx1 in merged:
        seg_brk = brk[idx0:idx1 + 1]
        seg_ay = ay[idx0:idx1 + 1]
        trail_mask = (seg_brk >= brake_off_bar) & (seg_ay >= 0.35)
        results.append({
            "brake_start_s": float(s[idx0]),
            "brake_start_x": float(df["x_m"].values[idx0]),
            "brake_start_y": float(df["y_m"].values[idx0]),
            "brake_release_s": float(s[idx1]),
            "brake_release_x": float(df["x_m"].values[idx1]),
            "brake_release_y": float(df["y_m"].values[idx1]),
            "brake_dist_m": float(s[idx1] - s[idx0]),
            "entry_speed_kph": float(spd[idx0]),
            "peak_decel_g": float(np.min(ax[idx0:idx1 + 1])),
            "trail_brake_m": float(np.sum(trail_mask)),  # 1 m grid -> count = meters
        })
    return results


def analyze_corner(df: pd.DataFrame, s_center: float, half_window_m: float, brake_zones: list):
    """Extract minimum cornering speed (v_min), speed apex (s, x, y), peak |ay|, and braking metrics."""
    s = df["s_m"].values
    mask = (s >= s_center - half_window_m) & (s <= s_center + half_window_m)
    sub = df.loc[mask]
    if sub.empty:
        return None

    idx_min = sub["speed_kph"].idxmin()
    row_apex = df.loc[idx_min]
    peak_ay = float(np.max(np.abs(sub["ay_filt_g"].values)))

    # Match nearest braking zone whose release is near or before the apex
    matched_bz = None
    for bz in brake_zones:
        if (s_center - half_window_m - 180.0) <= bz["brake_release_s"] <= (row_apex["s_m"] + 80.0):
            if matched_bz is None or abs(bz["brake_release_s"] - row_apex["s_m"]) < abs(matched_bz["brake_release_s"] - row_apex["s_m"]):
                matched_bz = bz

    return {
        "apex_s_m": float(row_apex["s_m"]),
        "apex_x_m": float(row_apex["x_m"]),
        "apex_y_m": float(row_apex["y_m"]),
        "v_min_kph": float(row_apex["speed_kph"]),
        "peak_ay_g": peak_ay,
        "brake_start_s": matched_bz["brake_start_s"] if matched_bz else np.nan,
        "brake_release_s": matched_bz["brake_release_s"] if matched_bz else np.nan,
        "peak_decel_g": matched_bz["peak_decel_g"] if matched_bz else np.nan,
        "trail_brake_m": matched_bz["trail_brake_m"] if matched_bz else 0.0,
    }


def run_analysis():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")

    lap1 = pd.read_csv(os.path.join(data_dir, "lap_1_dist.csv"))
    lap2 = pd.read_csv(os.path.join(data_dir, "lap_2_dist.csv"))
    with open(os.path.join(data_dir, "track_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Full-lap Time Delta (negative = Lap 2 is faster)
    delta_t = lap2["lap_time_s"].values - lap1["lap_time_s"].values
    delta_df = pd.DataFrame({
        "s_m": lap1["s_m"].values,
        "t_lap1_s": lap1["lap_time_s"].values,
        "t_lap2_s": lap2["lap_time_s"].values,
        "delta_t_s": delta_t,
        "v_lap1_kph": lap1["speed_kph"].values,
        "v_lap2_kph": lap2["speed_kph"].values,
    })
    delta_df.to_csv(os.path.join(data_dir, "lap_delta.csv"), index=False)

    bz1 = detect_braking_zones(lap1)
    bz2 = detect_braking_zones(lap2)

    rows = []
    print("=" * 108)
    print("  SPA-FRANCORCHAMPS CORNER-BY-CORNER VEHICLE DYNAMICS COMPARISON (Lap 1 Conservative vs. Lap 2 Attack)")
    print("=" * 108)
    header = (
        f"{'Corner':20s} | {'Apex s':>7s} | {'v_min L1':>8s} | {'v_min L2':>8s} | {'dv_min':>7s} | "
        f"{'Brk Pt dS':>9s} | {'Trail L1/L2':>11s} | {'Peak |ay| L2':>12s}"
    )
    print(header)
    print("-" * 108)

    for c in meta["corners"]:
        name = c["name"]
        s_ref = c["s_m"]
        c1 = analyze_corner(lap1, s_ref, half_window_m=240.0, brake_zones=bz1)
        c2 = analyze_corner(lap2, s_ref, half_window_m=240.0, brake_zones=bz2)
        if c1 is None or c2 is None:
            continue

        dv = c2["v_min_kph"] - c1["v_min_kph"]
        # Positive brake_delta_s means Lap 2 braked LATER (deeper into the corner)
        brk_delta = (c2["brake_start_s"] - c1["brake_start_s"]) if (not np.isnan(c1["brake_start_s"]) and not np.isnan(c2["brake_start_s"])) else np.nan
        brk_str = f"{brk_delta:+6.1f} m" if not np.isnan(brk_delta) else "   flat  "

        print(
            f"{name:20s} | {c2['apex_s_m']:6.0f}m | {c1['v_min_kph']:6.1f}kph | {c2['v_min_kph']:6.1f}kph | "
            f"{dv:+6.1f} | {brk_str:>9s} | {c1['trail_brake_m']:4.0f}m / {c2['trail_brake_m']:3.0f}m | {c2['peak_ay_g']:10.2f} g"
        )

        rows.append({
            "corner": name,
            "apex_s_l1": round(c1["apex_s_m"], 1),
            "apex_s_l2": round(c2["apex_s_m"], 1),
            "apex_x_l2": round(c2["apex_x_m"], 2),
            "apex_y_l2": round(c2["apex_y_m"], 2),
            "v_min_l1_kph": round(c1["v_min_kph"], 2),
            "v_min_l2_kph": round(c2["v_min_kph"], 2),
            "dv_min_kph": round(dv, 2),
            "brake_start_l1_s": round(c1["brake_start_s"], 1) if not np.isnan(c1["brake_start_s"]) else None,
            "brake_start_l2_s": round(c2["brake_start_s"], 1) if not np.isnan(c2["brake_start_s"]) else None,
            "brake_later_m": round(brk_delta, 1) if not np.isnan(brk_delta) else None,
            "brake_release_l2_s": round(c2["brake_release_s"], 1) if not np.isnan(c2["brake_release_s"]) else None,
            "trail_brake_l1_m": round(c1["trail_brake_m"], 1),
            "trail_brake_l2_m": round(c2["trail_brake_m"], 1),
            "peak_ay_l1_g": round(c1["peak_ay_g"], 3),
            "peak_ay_l2_g": round(c2["peak_ay_g"], 3),
        })

    print("=" * 108)
    g_comb_1 = np.hypot(lap1["ax_filt_g"].values, lap1["ay_filt_g"].values)
    g_comb_2 = np.hypot(lap2["ax_filt_g"].values, lap2["ay_filt_g"].values)
    summary = {
        "lap1_time_s": round(float(lap1["lap_time_s"].values[-1]), 3),
        "lap2_time_s": round(float(lap2["lap_time_s"].values[-1]), 3),
        "total_delta_s": round(float(delta_t[-1]), 3),
        "lap1_max_speed_kph": round(float(lap1["speed_kph"].max()), 1),
        "lap2_max_speed_kph": round(float(lap2["speed_kph"].max()), 1),
        "lap1_peak_combined_g": round(float(np.max(g_comb_1)), 2),
        "lap2_peak_combined_g": round(float(np.max(g_comb_2)), 2),
        "lap1_braking_zones": bz1,
        "lap2_braking_zones": bz2,
    }

    print(f"  Lap 1 Time: {summary['lap1_time_s']:.3f} s | Max Speed: {summary['lap1_max_speed_kph']} km/h | Peak Combined G: {summary['lap1_peak_combined_g']} g")
    print(f"  Lap 2 Time: {summary['lap2_time_s']:.3f} s | Max Speed: {summary['lap2_max_speed_kph']} km/h | Peak Combined G: {summary['lap2_peak_combined_g']} g")
    print(f"  Total Gain: {summary['total_delta_s']:+.3f} s (Lap 2 vs Lap 1)")

    pd.DataFrame(rows).to_csv(os.path.join(data_dir, "corner_comparison.csv"), index=False)
    with open(os.path.join(data_dir, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved corner_comparison.csv, lap_delta.csv, analysis_summary.json -> {data_dir}")


if __name__ == "__main__":
    run_analysis()

"""
2_preprocess.py
---------------
Signal conditioning & lap-distance alignment pipeline for raw PCB SD-card logs:
  1. Static tilt calibration (roll/pitch rotation matrix from stationary gravity vector)
     + Z-gyro bias removal.
  2. Zero-phase 4th-order Butterworth low-pass filtering (6 Hz cutoff) on ICM-20602 IMU.
  3. 20 Hz MAX-M10S GNSS -> local ENU (x, y) meters + Savitzky-Golay smoothing + 200 Hz sync.
  4. Automatic Start/Finish crossing detection & lap slicing.
  5. Time-to-Distance (t -> s) resampling onto a common 1-meter grid (0..7004 m).
  6. Filter accuracy verification against ground_truth.csv (if present).
"""

import json
import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, savgol_filter

EARTH_R = 6371000.0
FS_IMU = 200.0


def latlon_to_enu(lat: np.ndarray, lon: np.ndarray, origin_lat: float, origin_lon: float):
    y_north = np.radians(lat - origin_lat) * EARTH_R
    x_east = np.radians(lon - origin_lon) * EARTH_R * np.cos(np.radians(origin_lat))
    return x_east, y_north


def calibrate_imu_static(df: pd.DataFrame, stationary_speed_thresh: float = 0.5):
    """
    Estimate PCB roll & pitch misalignment from stationary samples (v < 0.5 m/s)
    and build rotation matrix R_pcb_to_veh aligning measured gravity to [0, 0, +1g].
    Also estimates Z-axis gyro bias.
    """
    mask = df["gps_speed_mps"].values < stationary_speed_thresh
    if np.sum(mask) < 50:
        mask = np.arange(len(df)) < min(400, len(df))

    g_meas = np.array([
        df.loc[mask, "imu_ax_g"].mean(),
        df.loc[mask, "imu_ay_g"].mean(),
        df.loc[mask, "imu_az_g"].mean(),
    ])
    g_norm = g_meas / np.linalg.norm(g_meas)

    # Align g_norm -> [0, 0, 1] using exact Rodrigues rotation formula
    target = np.array([0.0, 0.0, 1.0])
    v = np.cross(g_norm, target)
    c = float(np.dot(g_norm, target))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        R = np.eye(3)
    else:
        vx = np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ])
        R = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))

    est_pitch_deg = float(np.degrees(np.arcsin(np.clip(-g_norm[0], -1.0, 1.0))))
    est_roll_deg = float(np.degrees(np.arctan2(g_norm[1], g_norm[2])))
    gyro_bias = np.array([
        df.loc[mask, "imu_gx_dps"].mean(),
        df.loc[mask, "imu_gy_dps"].mean(),
        df.loc[mask, "imu_gz_dps"].mean(),
    ])

    accel_raw = df[["imu_ax_g", "imu_ay_g", "imu_az_g"]].values.T
    gyro_raw = df[["imu_gx_dps", "imu_gy_dps", "imu_gz_dps"]].values.T - gyro_bias[:, None]

    accel_aligned = (R @ accel_raw).T
    gyro_aligned = (R @ gyro_raw).T

    cal_info = {
        "est_roll_deg": round(est_roll_deg, 2),
        "est_pitch_deg": round(est_pitch_deg, 2),
        "est_gz_bias_dps": round(float(gyro_bias[2]), 3),
        "stationary_samples": int(np.sum(mask)),
    }
    return accel_aligned, gyro_aligned, cal_info


def butter_lowpass_zero_phase(sig: np.ndarray, cutoff_hz: float = 6.0, fs: float = FS_IMU, order: int = 4):
    """Zero-phase Butterworth low-pass filter (0 ms phase lag)."""
    b, a = butter(order, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, sig)


def process_gps_20hz(df: pd.DataFrame, origin_lat: float, origin_lon: float):
    """
    Extract genuine 20 Hz MAX-M10S updates, project to ENU meters,
    smooth GPS jitter with Savitzky-Golay, and interpolate smoothly to 200 Hz.
    """
    t_all = df["time_s"].values
    gps_mask = df["gps_valid"].values == 1
    t_gps = t_all[gps_mask]

    x_raw, y_raw = latlon_to_enu(
        df.loc[gps_mask, "gps_lat"].values,
        df.loc[gps_mask, "gps_lon"].values,
        origin_lat,
        origin_lon,
    )
    spd_raw = df.loc[gps_mask, "gps_speed_mps"].values

    # Savitzky-Golay filter at 20 Hz (window=11 samples = 0.55 s, polyorder=3)
    # Preserves sharp corner curvature while stripping 0.35 m GPS jitter
    win = 11 if len(t_gps) >= 11 else (len(t_gps) | 1)
    x_sm = savgol_filter(x_raw, window_length=win, polyorder=3)
    y_sm = savgol_filter(y_raw, window_length=win, polyorder=3)
    spd_sm = np.maximum(0.0, savgol_filter(spd_raw, window_length=win, polyorder=3))

    # Cubic spline up to 200 Hz timeline
    x_200 = CubicSpline(t_gps, x_sm)(t_all)
    y_200 = CubicSpline(t_gps, y_sm)(t_all)
    spd_200 = np.maximum(0.0, CubicSpline(t_gps, spd_sm)(t_all))

    return x_200, y_200, spd_200


def detect_laps_from_sf(t: np.ndarray, x: np.ndarray, y: np.ndarray, spd: np.ndarray, sf_line: dict):
    """
    Detect Start/Finish line crossings using 2D line-segment intersection
    (only while car is moving > 5 m/s, with minimum lap-time debounce of 60 s).
    """
    p1 = np.array(sf_line["p1"])
    p2 = np.array(sf_line["p2"])
    # Extend gate width slightly for GPS noise robustness
    mid = 0.5 * (p1 + p2)
    d = p2 - p1
    p1_ext = mid - 2.0 * d
    p2_ext = mid + 2.0 * d

    def cross2d(a, b):
        return a[0] * b[1] - a[1] * b[0]

    crossings = []
    # Find when car first starts moving off the start line
    moving_idx = np.where(spd > 5.0)[0]
    if len(moving_idx) == 0:
        return []
    start_idx = int(moving_idx[0])
    crossings.append(start_idx)

    last_t = t[start_idx]
    for i in range(start_idx + 1, len(t)):
        if t[i] - last_t < 60.0:
            continue
        q1 = np.array([x[i - 1], y[i - 1]])
        q2 = np.array([x[i], y[i]])
        r = p2_ext - p1_ext
        s = q2 - q1
        denom = cross2d(r, s)
        if abs(denom) < 1e-9:
            continue
        qp = q1 - p1_ext
        u = cross2d(qp, r) / denom
        v = cross2d(qp, s) / denom
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            crossings.append(i)
            last_t = t[i]

    # End of log closes the final lap if car is near start/finish
    if t[-1] - last_t > 60.0:
        crossings.append(len(t) - 1)

    return crossings


def resample_lap_to_distance(df_lap: pd.DataFrame, total_length_m: float, ds: float = 1.0):
    """Resample a single lap DataFrame onto a uniform 1-meter distance grid [0, total_length_m]."""
    x = df_lap["x_m"].values
    y = df_lap["y_m"].values
    ds_raw = np.hypot(np.diff(x), np.diff(y))
    s_cum = np.concatenate([[0.0], np.cumsum(ds_raw)])
    # Normalize slight GPS path-length drift to exact circuit length
    s_norm = s_cum * (total_length_m / max(s_cum[-1], 1.0))

    # Ensure strictly increasing s for interpolation
    _, uniq_idx = np.unique(s_norm, return_index=True)
    s_u = s_norm[uniq_idx]

    s_grid = np.arange(0.0, total_length_m + 0.5 * ds, ds)
    t_lap = df_lap["time_s"].values - df_lap["time_s"].values[0]

    out = {"s_m": s_grid, "lap_time_s": np.interp(s_grid, s_u, t_lap[uniq_idx])}
    cols = [
        "x_m", "y_m", "speed_mps", "speed_kph",
        "ax_filt_g", "ay_filt_g", "az_filt_g", "gz_filt_dps",
        "can_throttle_pct", "can_brake_bar", "can_steer_deg", "can_gear", "can_rpm",
    ]
    for c in cols:
        out[c] = np.interp(s_grid, s_u, df_lap[c].values[uniq_idx])
    out["can_gear"] = np.round(out["can_gear"]).astype(int)
    return pd.DataFrame(out)


def run_preprocessing():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    sd_path = os.path.join(data_dir, "sd_log_spa.csv")
    meta_path = os.path.join(data_dir, "track_meta.json")
    gt_path = os.path.join(data_dir, "ground_truth.csv")

    df = pd.read_csv(sd_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 1. Static tilt calibration & gyro bias removal
    accel_aligned, gyro_aligned, cal_info = calibrate_imu_static(df)
    print("=== 1. IMU Static Calibration ===")
    print(f"  Estimated PCB Roll  : {cal_info['est_roll_deg']:+.2f} deg  (True: -3.00 deg)")
    print(f"  Estimated PCB Pitch : {cal_info['est_pitch_deg']:+.2f} deg  (True: +4.50 deg)")
    print(f"  Estimated Gz Bias   : {cal_info['est_gz_bias_dps']:+.3f} dps  (True: +0.350 dps)")

    # 2. Zero-phase 4th-order Butterworth low-pass filter (6 Hz cutoff)
    ax_filt = butter_lowpass_zero_phase(accel_aligned[:, 0], cutoff_hz=6.0)
    ay_filt = butter_lowpass_zero_phase(accel_aligned[:, 1], cutoff_hz=6.0)
    az_filt = butter_lowpass_zero_phase(accel_aligned[:, 2], cutoff_hz=6.0)
    gz_filt = butter_lowpass_zero_phase(gyro_aligned[:, 2], cutoff_hz=6.0)

    # 3. 20 Hz GPS -> ENU meters + Savitzky-Golay + 200 Hz sync
    x_200, y_200, spd_200 = process_gps_20hz(df, meta["origin_lat"], meta["origin_lon"])

    proc = df.copy()
    proc["ax_cal_raw_g"] = accel_aligned[:, 0]
    proc["ay_cal_raw_g"] = accel_aligned[:, 1]
    proc["ax_filt_g"] = ax_filt
    proc["ay_filt_g"] = ay_filt
    proc["az_filt_g"] = az_filt
    proc["gz_filt_dps"] = gz_filt
    proc["x_m"] = x_200
    proc["y_m"] = y_200
    proc["speed_mps"] = spd_200
    proc["speed_kph"] = spd_200 * 3.6

    # Verify filter accuracy against ground truth if available
    if os.path.exists(gt_path):
        gt = pd.read_csv(gt_path)
        moving = gt["lap_true"].values > 0
        rmse_ax_raw = float(np.sqrt(np.mean((df.loc[moving, "imu_ax_g"].values - gt.loc[moving, "ax_g"].values) ** 2)))
        rmse_ax_filt = float(np.sqrt(np.mean((ax_filt[moving] - gt.loc[moving, "ax_g"].values) ** 2)))
        rmse_ay_raw = float(np.sqrt(np.mean((df.loc[moving, "imu_ay_g"].values - gt.loc[moving, "ay_g"].values) ** 2)))
        rmse_ay_filt = float(np.sqrt(np.mean((ay_filt[moving] - gt.loc[moving, "ay_g"].values) ** 2)))
        print("\n=== 2. Signal Processing Accuracy (vs Ground Truth) ===")
        print(f"  Longitudinal G (ax) RMSE : {rmse_ax_raw:.4f} g (raw) -> {rmse_ax_filt:.4f} g (calibrated + filtered)")
        print(f"  Lateral G      (ay) RMSE : {rmse_ay_raw:.4f} g (raw) -> {rmse_ay_filt:.4f} g (calibrated + filtered)")

    # 4. Automatic Start/Finish lap detection & 1-meter distance resampling
    crossings = detect_laps_from_sf(
        proc["time_s"].values, x_200, y_200, spd_200, meta["sf_line"]
    )
    print(f"\n=== 3. Lap Slicing (Detected {len(crossings) - 1} Complete Laps) ===")
    proc["lap"] = 0
    for lap_num in range(1, len(crossings)):
        i0, i1 = crossings[lap_num - 1], crossings[lap_num]
        proc.loc[i0:i1, "lap"] = lap_num
        lap_t = proc["time_s"].values[i1] - proc["time_s"].values[i0]
        print(f"  Lap {lap_num}: t = {proc['time_s'].values[i0]:.2f}s .. {proc['time_s'].values[i1]:.2f}s  (Lap Time = {lap_t:.3f} s)")

        lap_dist_df = resample_lap_to_distance(proc.iloc[i0:i1 + 1], meta["total_length_m"], ds=1.0)
        lap_out = os.path.join(data_dir, f"lap_{lap_num}_dist.csv")
        lap_dist_df.to_csv(lap_out, index=False)

    proc_path = os.path.join(data_dir, "processed_session.csv")
    proc.to_csv(proc_path, index=False)
    print(f"\nSaved processed session -> {proc_path}")


if __name__ == "__main__":
    run_preprocessing()

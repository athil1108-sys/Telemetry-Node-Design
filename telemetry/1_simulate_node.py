"""
1_simulate_node.py
------------------
Hardware-faithful telemetry simulator for the STM32F405 + ICM-20602 + MAX-M10S + TJA1051T-3
Vehicle Dynamics Telemetry Node on Circuit de Spa-Francorchamps, Belgium (7,004 m).

Outputs (to telemetry/data/):
  - sd_log_spa.csv    : Exact MicroSD CSV log produced by the PCB (200 Hz IMU, 20 Hz GPS, 50 Hz CAN)
  - ground_truth.csv  : True noise-free vehicle dynamics for validating filters & detectors
  - track_meta.json   : Track reference origin, start/finish line, and named Spa corner zones
"""

import json
import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

# ---------------------------------------------------------------------------
# 1. Circuit de Spa-Francorchamps Geometry (anchored at Start/Finish, Belgium)
# ---------------------------------------------------------------------------
ORIGIN_LAT = 50.4372   # degrees North (Start/Finish straight)
ORIGIN_LON = 5.9714    # degrees East
EARTH_R = 6371000.0    # meters
SPA_TARGET_LENGTH_M = 7004.0

# Accurate Circuit de Spa-Francorchamps centerline traced from the official circuit map
# (classic broadcast orientation: La Source bottom-left, Kemmel up-right, Les Combes top-right,
#  Bruxelles far-right, Pouhon mid-right, Stavelot bottom-right, Bus Stop bottom-left).
# Shifted so Start/Finish sits at (0, 0) and scaled to exactly 7,004 m.
_SPA_MAP_PTS = np.array([
    [185, 165],  # Start / Finish line (heading SW toward La Source)
    [105, 108],  # Braking for T1 La Source
    [ 18,  52],  # T1 La Source entry
    [  8,  68],  # T1 La Source apex (tight right hairpin)
    [ 28, 125],  # Exit La Source
    [ 70, 210],  # T2 downhill kink
    [130, 275],  # Approach to Eau Rouge
    [180, 322],  # T3 Eau Rouge (left)
    [212, 368],  # T4 Raidillon (right climb)
    [265, 385],  # T5 Raidillon crest (left onto Kemmel)
    [385, 468],  # T6 Kemmel Straight (early)
    [550, 525],  # Kemmel Straight (mid)
    [695, 568],  # Kemmel Straight (braking zone)
    [765, 588],  # T7 Les Combes (right)
    [805, 560],  # T8 Les Combes (left)
    [868, 578],  # T9 Malmedy (right)
    [925, 515],  # Downhill to Bruxelles
    [975, 462],  # T10 Bruxelles entry
    [982, 432],  # T10 Bruxelles apex (180 deg right)
    [955, 420],  # T10 Bruxelles exit
    [912, 468],  # Short chute to T11
    [878, 488],  # T11 No-Name (left)
    [805, 460],  # Approach to Pouhon
    [710, 436],  # Entry to Pouhon
    [648, 412],  # T12 Pouhon first apex (fast double-left)
    [630, 362],  # T12 Pouhon mid
    [655, 305],  # T12 Pouhon exit
    [745, 272],  # Chute to Campus
    [825, 245],  # Approach to Campus
    [858, 215],  # T13 Campus / Fagnes (right)
    [845, 165],  # T14 Campus (left)
    [908, 122],  # Approach to Stavelot
    [962,  85],  # T15 Stavelot entry (right)
    [948,  45],  # T15 Stavelot exit
    [902,  12],  # T16 Courbe Paul Frere
    [842,  16],  # Exit Paul Frere
    [762,  68],  # Back flat-out (early)
    [702, 135],  # Back flat-out (approach Blanchimont)
    [645, 205],  # T17 Blanchimont (fast left)
    [555, 245],  # T18 kink
    [492, 252],  # T18 apex
    [395, 205],  # Approach to Bus Stop Chicane
    [305, 182],  # Braking for Bus Stop
    [254, 168],  # T19 Bus Stop Chicane (right)
    [245, 204],  # T20 Bus Stop Chicane (left)
    [226, 202],  # Exit Bus Stop
    [204, 182],  # Back onto Start/Finish straight
], dtype=float)
SPA_WAYPOINTS_RAW = _SPA_MAP_PTS - _SPA_MAP_PTS[0]

# Named corner reference distances (approximate fraction of lap) for reporting
SPA_CORNERS = [
    ("T1 La Source",        0.065),
    ("T3-5 Eau Rouge/Raid", 0.170),
    ("T7-9 Les Combes",     0.355),
    ("T10 Bruxelles",       0.440),
    ("T11 No-Name",         0.485),
    ("T12 Pouhon",          0.565),
    ("T13-14 Campus",       0.660),
    ("T15 Stavelot",        0.720),
    ("T17 Blanchimont",     0.835),
    ("T19-20 Bus Stop",     0.960),
]


def build_spa_centerline(ds: float = 1.0):
    """Build a smooth C2-continuous closed spline of Spa scaled to 7,004 m."""
    pts = np.vstack([SPA_WAYPOINTS_RAW, SPA_WAYPOINTS_RAW[0]])
    seg_len = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    u_raw = np.concatenate([[0.0], np.cumsum(seg_len)])

    cs_x_raw = CubicSpline(u_raw, pts[:, 0], bc_type="periodic")
    cs_y_raw = CubicSpline(u_raw, pts[:, 1], bc_type="periodic")

    # Fine arc-length integration to scale exactly to 7,004 m
    u_fine = np.linspace(0, u_raw[-1], 20000, endpoint=False)
    dx_f = cs_x_raw(u_fine, 1)
    dy_f = cs_y_raw(u_fine, 1)
    du = u_fine[1] - u_fine[0]
    raw_length = np.sum(np.hypot(dx_f, dy_f)) * du
    scale = SPA_TARGET_LENGTH_M / raw_length

    pts_scaled = pts * scale
    seg_s = np.hypot(np.diff(pts_scaled[:, 0]), np.diff(pts_scaled[:, 1]))
    u_sc = np.concatenate([[0.0], np.cumsum(seg_s)])
    cs_x = CubicSpline(u_sc, pts_scaled[:, 0], bc_type="periodic")
    cs_y = CubicSpline(u_sc, pts_scaled[:, 1], bc_type="periodic")

    # Re-parameterize uniformly by true arc-length s (every ds meters)
    u_dense = np.linspace(0, u_sc[-1], 40000)
    x_d, y_d = cs_x(u_dense), cs_y(u_dense)
    s_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_d), np.diff(y_d)))])
    total_len = s_d[-1]

    n_pts = int(round(total_len / ds))
    s_grid = np.linspace(0.0, total_len, n_pts, endpoint=False)
    x = np.interp(s_grid, s_d, x_d)
    y = np.interp(s_grid, s_d, y_d)

    # Periodic derivatives w.r.t. arc length s
    x_ext = np.append(x, x[0])
    y_ext = np.append(y, y[0])
    s_ext = np.append(s_grid, total_len)
    sp_x = CubicSpline(s_ext, x_ext, bc_type="periodic")
    sp_y = CubicSpline(s_ext, y_ext, bc_type="periodic")

    dx = sp_x(s_grid, 1)
    dy = sp_y(s_grid, 1)
    ddx = sp_x(s_grid, 2)
    ddy = sp_y(s_grid, 2)

    speed_norm = np.hypot(dx, dy)
    curvature = (dx * ddy - dy * ddx) / (speed_norm ** 3 + 1e-12)  # +left, -right
    heading = np.arctan2(dy, dx)  # ENU yaw (rad)
    normal_x = -dy / speed_norm   # Left-hand normal
    normal_y = dx / speed_norm

    return {
        "s": s_grid,
        "total_length": float(total_len),
        "x": x,
        "y": y,
        "dx": dx / speed_norm,
        "dy": dy / speed_norm,
        "nx": normal_x,
        "ny": normal_y,
        "curvature": curvature,
        "heading": heading,
    }


def solve_lap_physics(track: dict, style: str = "attack"):
    """
    Quasi-steady-state forward-backward lap-time physics solver (GGV friction ellipse).
    Models an F3/GT3-class race car with speed-dependent aero downforce.
    """
    s = track["s"]
    n = len(s)
    ds = s[1] - s[0]
    g = 9.81

    # Different lateral racing lines (offset in meters from centerline, +/- 5 m track half-width)
    # Attack line hugs the inside of corners (reduces effective curvature slightly)
    kappa_base = track["curvature"]
    if style == "attack":
        grip_scale = 0.98
        brake_scale = 1.00
        accel_scale = 1.00
        # Optimal apex hugging: shift toward inside of corners
        lat_offset = np.clip(kappa_base * 320.0, -3.2, 3.2)
        kappa_eff = kappa_base * 0.94  # wider effective radius by using full track width
        v_top = 86.0  # ~310 km/h
    else:
        # Conservative lap: slightly earlier braking, lower tire utilization, misses apexes
        grip_scale = 0.89
        brake_scale = 0.87
        accel_scale = 0.93
        lat_offset = np.clip(kappa_base * 140.0, -1.6, 1.6)
        kappa_eff = kappa_base * 1.02
        v_top = 83.5  # ~300 km/h

    x_line = track["x"] + lat_offset * track["nx"]
    y_line = track["y"] + lat_offset * track["ny"]

    # Speed-dependent aero grip (base mechanical + downforce)
    def ay_max(v):
        return grip_scale * g * (1.55 + 0.00018 * v * v)

    def ax_brk_max(v):
        return brake_scale * g * (1.75 + 0.00022 * v * v)

    def ax_acc_max(v):
        # Power-limited acceleration curve (strong low-speed, tapers with drag)
        return accel_scale * g * np.maximum(0.08, 1.05 - 0.0095 * v)

    # Step 1: Pure cornering speed limit at every meter (2 fixed-point iterations for aero)
    v_lim = np.full(n, v_top)
    abs_k = np.abs(kappa_eff)
    for _ in range(3):
        v_corner = np.sqrt(ay_max(v_lim) / np.maximum(abs_k, 1e-6))
        v_lim = np.minimum(v_top, v_corner)

    # Step 2: Run 2 laps of forward/backward passes to achieve periodic boundary conditions
    v = v_lim.copy()
    for _ in range(2):
        # Forward pass (acceleration)
        for i in range(n):
            nxt = (i + 1) % n
            ay = v[i] * v[i] * abs_k[i]
            ratio = min(0.995, ay / ay_max(v[i]))
            ax_avail = ax_acc_max(v[i]) * np.sqrt(max(0.0, 1.0 - ratio * ratio))
            v_next = np.sqrt(v[i] * v[i] + 2.0 * ax_avail * ds)
            if v_next < v[nxt]:
                v[nxt] = v_next

        # Backward pass (braking + trail-braking along friction ellipse)
        for i in range(n - 1, -1, -1):
            prv = (i - 1) % n
            ay = v[i] * v[i] * abs_k[i]
            ratio = min(0.995, ay / ay_max(v[i]))
            # Trail-braking factor: attack lap uses full friction ellipse, conservative coasts slightly
            ellipse_exp = 2.0 if style == "attack" else 1.55
            ax_avail = ax_brk_max(v[i]) * (max(0.0, 1.0 - ratio ** ellipse_exp) ** (1.0 / ellipse_exp))
            v_prev = np.sqrt(v[i] * v[i] + 2.0 * ax_avail * ds)
            if v_prev < v[prv]:
                v[prv] = v_prev

    # Compute exact time, longitudinal/lateral acceleration, and yaw rate along s
    v_avg = 0.5 * (v + np.roll(v, -1))
    dt_seg = ds / np.maximum(v_avg, 1.0)
    t_s = np.concatenate([[0.0], np.cumsum(dt_seg[:-1])])
    lap_time = float(np.sum(dt_seg))

    ax_s = (np.roll(v, -1) ** 2 - v ** 2) / (2.0 * ds)  # m/s^2
    ay_s = (v ** 2) * kappa_eff                         # m/s^2 (+left, -right)
    yaw_rate_s = v * kappa_eff                          # rad/s

    # CAN bus driver inputs derived from vehicle state
    throttle = np.clip((ax_s / np.maximum(ax_acc_max(v), 0.5)) * 100.0, 0.0, 100.0)
    brake_bar = np.clip((-ax_s / np.maximum(ax_brk_max(v), 0.5)) * 110.0, 0.0, 115.0)
    # Zero out tiny numerical throttle during braking and vice versa
    throttle[brake_bar > 3.0] = 0.0
    brake_bar[throttle > 5.0] = 0.0

    # Steering wheel angle (deg) proportional to curvature + understeer gradient
    steer_deg = np.clip(np.degrees(kappa_eff * 2.85) * 12.0 + (ay_s / g) * 4.5, -180.0, 180.0)

    # Simple 6-speed gearbox model
    gear_thresholds = [0, 26, 38, 50, 62, 74, 120]
    gear = np.digitize(v, gear_thresholds)
    gear = np.clip(gear, 1, 6)
    gear_ratios = np.array([0, 3.1, 2.35, 1.85, 1.48, 1.22, 1.02])
    rpm = np.clip(3500 + v * gear_ratios[gear] * 105.0, 3200, 11500)

    return {
        "style": style,
        "lap_time": lap_time,
        "t": t_s,
        "s": s,
        "x": x_line,
        "y": y_line,
        "v": v,
        "ax": ax_s,
        "ay": ay_s,
        "yaw_rate": yaw_rate_s,
        "heading": track["heading"],
        "throttle": throttle,
        "brake_bar": brake_bar,
        "steer_deg": steer_deg,
        "gear": gear,
        "rpm": rpm,
    }


def enu_to_latlon(x_east: np.ndarray, y_north: np.ndarray):
    lat = ORIGIN_LAT + np.degrees(y_north / EARTH_R)
    lon = ORIGIN_LON + np.degrees(x_east / (EARTH_R * np.cos(np.radians(ORIGIN_LAT))))
    return lat, lon


def rotation_matrix_xyz(roll_deg: float, pitch_deg: float, yaw_deg: float):
    """Rotation matrix from Vehicle frame (X=fwd, Y=left, Z=up) to tilted PCB frame."""
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def simulate_pcb_session(seed: int = 42):
    rng = np.random.default_rng(seed)
    track = build_spa_centerline(ds=1.0)

    lap1 = solve_lap_physics(track, style="conservative")
    lap2 = solve_lap_physics(track, style="attack")

    print(f"Spa-Francorchamps length : {track['total_length']:.1f} m")
    print(f"Lap 1 (Conservative)     : {lap1['lap_time']:.3f} s")
    print(f"Lap 2 (Attack/Trail-Brk) : {lap2['lap_time']:.3f} s  (Delta: {lap2['lap_time'] - lap1['lap_time']:+.3f} s)")

    # Resample to 200 Hz MCU master clock (5 ms ticks)
    fs_imu = 200.0
    dt = 1.0 / fs_imu
    t_idle = 3.0  # 3 s stationary calibration window at start

    def sample_lap(lap_data, lap_num, t_offset):
        n_ticks = int(np.floor(lap_data["lap_time"] * fs_imu))
        t_local = np.arange(n_ticks) * dt
        t_src = lap_data["t"]
        out = {"time_s": t_local + t_offset, "lap_true": np.full(n_ticks, lap_num, dtype=int)}
        for key in ["s", "x", "y", "v", "ax", "ay", "yaw_rate", "throttle", "brake_bar", "steer_deg", "rpm"]:
            out[key] = np.interp(t_local, t_src, lap_data[key])
        # Unwrap heading before interpolating
        hdg_unwrapped = np.unwrap(lap_data["heading"])
        out["heading"] = np.interp(t_local, t_src, hdg_unwrapped)
        out["gear"] = np.round(np.interp(t_local, t_src, lap_data["gear"])).astype(int)
        return out

    # Stationary calibration segment
    n_idle = int(t_idle * fs_imu)
    idle = {
        "time_s": np.arange(n_idle) * dt,
        "lap_true": np.zeros(n_idle, dtype=int),
        "s": np.zeros(n_idle),
        "x": np.full(n_idle, lap1["x"][0]),
        "y": np.full(n_idle, lap1["y"][0]),
        "v": np.zeros(n_idle),
        "ax": np.zeros(n_idle),
        "ay": np.zeros(n_idle),
        "yaw_rate": np.zeros(n_idle),
        "heading": np.full(n_idle, lap1["heading"][0]),
        "throttle": np.zeros(n_idle),
        "brake_bar": np.full(n_idle, 15.0),  # Foot resting on brake in pit lane
        "steer_deg": np.zeros(n_idle),
        "gear": np.ones(n_idle, dtype=int),
        "rpm": np.full(n_idle, 2800.0),
    }

    s_lap1 = sample_lap(lap1, 1, t_idle)
    s_lap2 = sample_lap(lap2, 2, t_idle + lap1["lap_time"])

    # Concatenate full session
    gt = {k: np.concatenate([idle[k], s_lap1[k], s_lap2[k]]) for k in idle}
    N = len(gt["time_s"])
    t = gt["time_s"]
    g = 9.81

    # -----------------------------------------------------------------------
    # Hardware Imperfection Model 1: ICM-20602 (200 Hz)
    # -----------------------------------------------------------------------
    # True specific force in Vehicle Frame (in g): [ax, ay, +1g gravity]
    true_accel_veh_g = np.vstack([gt["ax"] / g, gt["ay"] / g, np.ones(N)])
    true_gyro_veh_dps = np.vstack([np.zeros(N), np.zeros(N), np.degrees(gt["yaw_rate"])])

    # Simulated PCB mounting misalignment (roll=-3.0°, pitch=+4.5°, yaw=+1.5°)
    R_veh_to_pcb = rotation_matrix_xyz(roll_deg=-3.0, pitch_deg=4.5, yaw_deg=1.5)
    accel_pcb = R_veh_to_pcb @ true_accel_veh_g
    gyro_pcb = R_veh_to_pcb @ true_gyro_veh_dps

    # Chassis/engine vibration (38 Hz & 72 Hz harmonics scaled by RPM/speed) + white noise
    vib_amp = 0.04 + 0.14 * (gt["v"] / 85.0)
    vib_x = vib_amp * (0.7 * np.sin(2 * np.pi * 38.0 * t) + 0.4 * np.sin(2 * np.pi * 72.0 * t))
    vib_y = vib_amp * (0.6 * np.cos(2 * np.pi * 41.0 * t) + 0.5 * np.sin(2 * np.pi * 68.0 * t))
    vib_z = vib_amp * (1.2 * np.sin(2 * np.pi * 35.0 * t) + 0.7 * np.cos(2 * np.pi * 76.0 * t))

    imu_ax = accel_pcb[0] + vib_x + rng.normal(0.0, 0.08, N)
    imu_ay = accel_pcb[1] + vib_y + rng.normal(0.0, 0.08, N)
    imu_az = accel_pcb[2] + vib_z + rng.normal(0.0, 0.12, N)

    # Gyro bias (0.35 deg/s Z-axis drift) + white noise
    imu_gx = gyro_pcb[0] + rng.normal(0.0, 0.4, N)
    imu_gy = gyro_pcb[1] + rng.normal(0.0, 0.4, N)
    imu_gz = gyro_pcb[2] + 0.35 + rng.normal(0.0, 0.45, N)

    # -----------------------------------------------------------------------
    # Hardware Imperfection Model 2: u-blox MAX-M10S (20 Hz -> every 10 ticks)
    # -----------------------------------------------------------------------
    gps_valid = (np.arange(N) % 10 == 0).astype(int)
    # Correlated + white GPS jitter (~0.35 m)
    x_gps = gt["x"] + rng.normal(0.0, 0.35, N)
    y_gps = gt["y"] + rng.normal(0.0, 0.35, N)
    lat_all, lon_all = enu_to_latlon(x_gps, y_gps)
    spd_gps = np.maximum(0.0, gt["v"] + rng.normal(0.0, 0.12, N))
    hdg_gps = (90.0 - np.degrees(gt["heading"])) % 360.0  # Compass heading (0=N, 90=E)

    # Hold previous sample between 20 Hz updates (like real STM32 logger)
    gps_idx = np.where(gps_valid == 1, np.arange(N), 0)
    gps_idx = np.maximum.accumulate(gps_idx)

    # -----------------------------------------------------------------------
    # Hardware Imperfection Model 3: TJA1051T-3 CAN Bus (50 Hz -> every 4 ticks)
    # -----------------------------------------------------------------------
    can_valid = (np.arange(N) % 4 == 0).astype(int)
    can_idx = np.where(can_valid == 1, np.arange(N), 0)
    can_idx = np.maximum.accumulate(can_idx)

    # Assemble exact SD-Card Log DataFrame
    sd_df = pd.DataFrame({
        "time_s": np.round(t, 4),
        "imu_ax_g": np.round(imu_ax, 5),
        "imu_ay_g": np.round(imu_ay, 5),
        "imu_az_g": np.round(imu_az, 5),
        "imu_gx_dps": np.round(imu_gx, 4),
        "imu_gy_dps": np.round(imu_gy, 4),
        "imu_gz_dps": np.round(imu_gz, 4),
        "gps_valid": gps_valid,
        "gps_lat": np.round(lat_all[gps_idx], 7),
        "gps_lon": np.round(lon_all[gps_idx], 7),
        "gps_speed_mps": np.round(spd_gps[gps_idx], 3),
        "gps_heading_deg": np.round(hdg_gps[gps_idx], 2),
        "can_valid": can_valid,
        "can_throttle_pct": np.round(gt["throttle"][can_idx], 1),
        "can_brake_bar": np.round(gt["brake_bar"][can_idx], 1),
        "can_steer_deg": np.round(gt["steer_deg"][can_idx], 1),
        "can_gear": gt["gear"][can_idx],
        "can_rpm": np.round(gt["rpm"][can_idx], 0).astype(int),
    })

    gt_df = pd.DataFrame({
        "time_s": np.round(t, 4),
        "lap_true": gt["lap_true"],
        "s_m": np.round(gt["s"], 2),
        "x_m": np.round(gt["x"], 3),
        "y_m": np.round(gt["y"], 3),
        "speed_mps": np.round(gt["v"], 3),
        "ax_g": np.round(gt["ax"] / g, 5),
        "ay_g": np.round(gt["ay"] / g, 5),
        "yaw_rate_dps": np.round(np.degrees(gt["yaw_rate"]), 4),
    })

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)
    sd_path = os.path.join(out_dir, "sd_log_spa.csv")
    gt_path = os.path.join(out_dir, "ground_truth.csv")
    meta_path = os.path.join(out_dir, "track_meta.json")

    sd_df.to_csv(sd_path, index=False)
    gt_df.to_csv(gt_path, index=False)

    meta = {
        "circuit": "Circuit de Spa-Francorchamps, Belgium",
        "origin_lat": ORIGIN_LAT,
        "origin_lon": ORIGIN_LON,
        "total_length_m": track["total_length"],
        "imu_mount_tilt_deg": {"roll": -3.0, "pitch": 4.5, "yaw": 1.5},
        "sf_line": {
            "p1": [float(track["x"][0] - 15 * track["nx"][0]), float(track["y"][0] - 15 * track["ny"][0])],
            "p2": [float(track["x"][0] + 15 * track["nx"][0]), float(track["y"][0] + 15 * track["ny"][0])],
        },
        "corners": [{"name": name, "s_m": round(frac * track["total_length"], 1)} for name, frac in SPA_CORNERS],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved {len(sd_df):,} rows ({t[-1]:.1f} s @ 200 Hz) to:")
    print(f"  -> {sd_path}")
    print(f"  -> {gt_path}")
    print(f"  -> {meta_path}")


if __name__ == "__main__":
    simulate_pcb_session()

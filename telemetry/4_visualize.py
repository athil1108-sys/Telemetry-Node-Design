"""
4_visualize.py
--------------
Generates clean white-background publication/report-grade telemetry dashboards for Spa-Francorchamps:
  1. 2_gg_diagram.png                : G-G Diagrams (Lap 1 Conservative vs. Lap 2 Attack/Trail-Braking)
  2. 3_spa_track_map.png             : Spa Track Map (Speed, Braking Points, Brake Release & Apexes)
  3. 4_lap_comparison_telemetry.png  : 3-Panel Telemetry Sheet vs. Distance (Speed, Throttle, Brake)
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# Crisp white publication theme
BG_FIG = "#ffffff"
BG_AX = "#ffffff"
GRID_COL = "#d0d7de"
EDGE_COL = "#57606a"
TXT_COL = "#1f2328"
SUB_TXT = "#424a53"
L1_COL = "#0969da"    # Royal Blue: Lap 1 (Conservative)
L2_COL = "#cf222e"    # Motorsport Red: Lap 2 (Attack / Trail-Braking)
ACC_COL = "#1a7f37"   # Forest Green
WARN_COL = "#d97706"  # Amber / Orange
CYAN_COL = "#0077b6"  # Deep Teal-Blue

plt.rcParams.update({
    "figure.facecolor": BG_FIG,
    "axes.facecolor": BG_AX,
    "axes.edgecolor": EDGE_COL,
    "axes.labelcolor": TXT_COL,
    "text.color": TXT_COL,
    "xtick.color": SUB_TXT,
    "ytick.color": SUB_TXT,
    "grid.color": GRID_COL,
    "grid.linestyle": "--",
    "grid.alpha": 0.85,
    "font.size": 10,
})


def plot_gg_diagrams(data_dir: str, plot_dir: str):
    lap1 = pd.read_csv(os.path.join(data_dir, "lap_1_dist.csv"))
    lap2 = pd.read_csv(os.path.join(data_dir, "lap_2_dist.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True, sharey=True)
    fig.suptitle("G-G Friction Circle Diagram — Spa-Francorchamps (Filtered ICM-20602 Data)",
                 fontsize=13, fontweight="bold", y=0.97)

    theta = np.linspace(0, 2 * np.pi, 200)
    titles = [
        f"Lap 1: Conservative ({lap1['lap_time_s'].iloc[-1]:.2f} s)",
        f"Lap 2: Attack / Trail-Braking ({lap2['lap_time_s'].iloc[-1]:.2f} s)",
    ]

    sc = None
    for ax, df, title in zip(axes, [lap1, lap2], titles):
        for r in [0.5, 1.0, 1.5, 2.0, 2.5]:
            ax.plot(r * np.cos(theta), r * np.sin(theta), color="#c8d1da", ls="--", lw=0.9)
            ax.text(0.06, -r - 0.14, f"{r:.1f}g", color="#6e7781", fontsize=8)
        ax.axhline(0, color="#8c959f", lw=1.0)
        ax.axvline(0, color="#8c959f", lw=1.0)

        sc = ax.scatter(
            df["ay_filt_g"], df["ax_filt_g"],
            c=df["speed_kph"], cmap="viridis", s=7, alpha=0.80, vmin=60, vmax=310
        )
        peak_comb = np.max(np.hypot(df["ax_filt_g"], df["ay_filt_g"]))
        peak_brk = np.min(df["ax_filt_g"])
        peak_lat = np.max(np.abs(df["ay_filt_g"]))
        ax.text(
            -2.65, 1.50,
            f"Peak Combined: {peak_comb:.2f} g\nPeak Braking : {peak_brk:.2f} g\nPeak Lateral : {peak_lat:.2f} g",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.4", facecolor="#f6f8fa", edgecolor=GRID_COL)
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Lateral Acceleration ay (g)  [Right (-) / Left (+)]")
        ax.set_xlim(-2.8, 2.8)
        ax.set_ylim(-3.2, 2.0)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(False)

    axes[0].set_ylabel("Longitudinal Acceleration ax (g)  [Braking (-) / Accel (+)]")
    cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.set_label("Vehicle Speed (km/h)", color=TXT_COL)

    plt.subplots_adjust(left=0.07, right=0.89, top=0.88, bottom=0.12, wspace=0.08)
    out = os.path.join(plot_dir, "2_gg_diagram.png")
    plt.savefig(out, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_spa_track_map(data_dir: str, plot_dir: str):
    lap2 = pd.read_csv(os.path.join(data_dir, "lap_2_dist.csv"))
    corners = pd.read_csv(os.path.join(data_dir, "corner_comparison.csv"))
    with open(os.path.join(data_dir, "analysis_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)

    fig, ax = plt.subplots(figsize=(12.5, 8.0))

    fig.suptitle("Circuit de Spa-Francorchamps — GPS Speed Map, Braking Points, Brake Release & Apexes",
                 fontsize=13, fontweight="bold", y=0.96)

    # Colored speed line for Lap 2
    pts = np.array([lap2["x_m"].values, lap2["y_m"].values]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="turbo", norm=plt.Normalize(60, 310), linewidth=4.2)
    lc.set_array(lap2["speed_kph"].values[:-1])
    ax.add_collection(lc)

    # Start / Finish marker
    ax.scatter(lap2["x_m"].iloc[0], lap2["y_m"].iloc[0], color="#1f2328", s=95, marker="s", zorder=6, label="Start / Finish")

    # Braking Points & Brake Release (Lap 2)
    bz2 = summary["lap2_braking_zones"]
    ax.scatter([b["brake_start_x"] for b in bz2], [b["brake_start_y"] for b in bz2],
               color="#cf222e", s=60, marker="v", edgecolors="#ffffff", lw=0.6, zorder=7, label="Braking Point (L2)")
    ax.scatter([b["brake_release_x"] for b in bz2], [b["brake_release_y"] for b in bz2],
               color=WARN_COL, s=46, marker="o", edgecolors="#ffffff", lw=0.6, zorder=7, label="Brake Release (L2)")

    # Corner Apexes & Custom non-overlapping label offsets
    ax.scatter(corners["apex_x_l2"], corners["apex_y_l2"],
               color=CYAN_COL, s=90, marker="*", edgecolors="#ffffff", lw=0.4, zorder=8, label="Speed Apex v_min (L2)")

    label_offsets = {
        "La Source":      (10, -24),
        "Eau Rouge/Raid": (-78, 14),
        "Les Combes":     (-12, 14),
        "Bruxelles":      (-25, -28),
        "No-Name":        (-15, 14),
        "Pouhon":         (-72, -10),
        "Campus":         (12, -8),
        "Stavelot":       (10, -14),
        "Blanchimont":    (-78, -22),
        "Bus Stop":       (12, 16),
    }

    for _, row in corners.iterrows():
        short_name = row["corner"].split(" ", 1)[1]
        dx, dy = label_offsets.get(short_name, (8, 8))
        ax.annotate(
            f"{short_name}\n({row['v_min_l2_kph']:.0f} kph)",
            xy=(row["apex_x_l2"], row["apex_y_l2"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, color=TXT_COL, fontweight="medium",
            arrowprops=dict(arrowstyle="-", color="#8c959f", lw=0.7),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=GRID_COL, alpha=0.92),
        )

    ax.autoscale()
    ax.margins(0.10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Track X (m) — Spa Map Frame")
    ax.set_ylabel("Track Y (m) — Spa Map Frame")
    ax.grid(True)
    ax.legend(facecolor="#ffffff", edgecolor=GRID_COL, loc="upper left", fontsize=9)

    cbar = fig.colorbar(lc, ax=ax, fraction=0.032, pad=0.025)
    cbar.set_label("Lap 2 Speed (km/h)", color=TXT_COL)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(plot_dir, "3_spa_track_map.png")
    plt.savefig(out, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_lap_comparison(data_dir: str, plot_dir: str):
    lap1 = pd.read_csv(os.path.join(data_dir, "lap_1_dist.csv"))
    lap2 = pd.read_csv(os.path.join(data_dir, "lap_2_dist.csv"))
    delta = pd.read_csv(os.path.join(data_dir, "lap_delta.csv"))

    s = lap1["s_m"].values
    fig, axes = plt.subplots(3, 1, figsize=(14, 9.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.35, 1.0, 1.0]})
    fig.suptitle(
        f"Spa-Francorchamps Telemetry — Lap 1 ({lap1['lap_time_s'].iloc[-1]:.2f} s) vs. "
        f"Lap 2 ({lap2['lap_time_s'].iloc[-1]:.2f} s)  |  Delta: {delta['delta_t_s'].iloc[-1]:+.2f} s",
        fontsize=13, fontweight="bold", y=0.975,
    )

    # Panel 1: Speed
    axes[0].plot(s, lap1["speed_kph"], color=L1_COL, lw=1.5, label="Lap 1 (Conservative)")
    axes[0].plot(s, lap2["speed_kph"], color=L2_COL, lw=1.7, label="Lap 2 (Attack / Trail-Braking)")
    axes[0].set_ylabel("Speed (km/h)")
    axes[0].set_ylim(40, 330)
    axes[0].legend(facecolor="#f6f8fa", edgecolor=GRID_COL, loc="lower right", ncol=2)

    # Panel 2: CAN Throttle (%)
    axes[1].plot(s, lap1["can_throttle_pct"], color=L1_COL, lw=1.3, alpha=0.85, label="Lap 1 Throttle")
    axes[1].plot(s, lap2["can_throttle_pct"], color=L2_COL, lw=1.4, label="Lap 2 Throttle")
    axes[1].set_ylabel("Throttle (%)")
    axes[1].set_ylim(-5, 112)
    axes[1].legend(facecolor="#f6f8fa", edgecolor=GRID_COL, loc="lower right", ncol=2, fontsize=8.5)

    # Panel 3: CAN Brake Pressure (bar)
    axes[2].plot(s, lap1["can_brake_bar"], color=L1_COL, lw=1.3, alpha=0.85, label="Lap 1 Brake")
    axes[2].plot(s, lap2["can_brake_bar"], color=L2_COL, lw=1.4, label="Lap 2 Brake")
    axes[2].set_ylabel("Brake (bar)")
    axes[2].set_ylim(-5, 122)
    axes[2].set_xlabel("Lap Distance s (m) — Spa-Francorchamps (7,004 m)")
    axes[2].legend(facecolor="#f6f8fa", edgecolor=GRID_COL, loc="upper right", ncol=2, fontsize=8.5)

    for ax in axes:
        ax.set_xlim(0, s[-1])
        ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(plot_dir, "4_lap_comparison_telemetry.png")
    plt.savefig(out, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out}")


def run_visualizations():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    plot_dir = os.path.join(base_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    print("Generating Spa-Francorchamps telemetry charts (white theme)...")
    plot_gg_diagrams(data_dir, plot_dir)
    plot_spa_track_map(data_dir, plot_dir)
    plot_lap_comparison(data_dir, plot_dir)
    print("All 3 plots generated successfully!")


if __name__ == "__main__":
    run_visualizations()

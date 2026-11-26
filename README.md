# GPS / IMU / CAN Telemetry Node for Vehicle Dynamics

A compact **4-layer motorsport data acquisition PCB** paired with a **Python vehicle dynamics & telemetry analysis pipeline**, inspired by Formula 1 data logging systems and validated on **Circuit de Spa-Francorchamps (7,004 m)**.

<p align="center">
  <img src="telemetry%20board.png" alt="4-Layer GPS/IMU/CAN Telemetry Node 3D Render" width="75%">
</p>

---

## Project Overview

Modern race cars rely on synchronized inertial, positioning, and vehicle bus telemetry to evaluate driver technique and chassis balance. This project covers both halves of a motorsport telemetry stack:

1. **Hardware (KiCad 4-Layer PCB — `43.6 mm × 64.2 mm`):** Compact automotive-safe data logger combining an **STM32F405** MCU, **200 Hz 6-axis IMU**, **20 Hz GNSS**, **CAN 2.0B transceiver**, **4-bit SDIO MicroSD** storage, and dual **12 V automotive / USB-C** power.
2. **Telemetry & Vehicle Dynamics Pipeline (Python):** Hardware-faithful sensor simulator (injecting PCB tilt, gyro bias, chassis vibration harmonics, and 20 Hz GPS jitter) + signal conditioning + cornering/braking analytics + motorsport visualizations.

---

## Hardware Architecture

### Key Components & BOM

| Subsystem | Part Number | Interface / Notes |
| :--- | :--- | :--- |
| **MCU** | `STM32F405RGT6` (LQFP-64) | 168 MHz Cortex-M4, 8 MHz HSE crystal, SWD debug header |
| **6-Axis IMU** | `ICM-20602` (LGA-16) | 10 MHz SPI1 + hardware `IMU_INT1` data-ready interrupt |
| **20 Hz GNSS** | `u-blox MAX-M10S` | UART1 + `1PPS` time-sync pulse + active antenna bias-T (50 Ω SMA) |
| **CAN Transceiver** | `TJA1051T/3` (SOIC-8) | `CAN1` remapped to `PB8/PB9`, 3.3 V `VIO`, split 120 Ω termination + `4.7 nF` EMI cap |
| **Storage** | `MicroSD` (`DM3AT-SF-PEJM5`) | 4-bit `SDIO` with 47 kΩ pull-ups on `D0–D3` & `CMD` |
| **Power Supply** | `TPS54302` + `AP2112K-3.3` | 12 V automotive front-end (PTC polyfuse + TVS + reverse-polarity) → 5 V Buck, Schottky OR-ing with USB-C `VBUS` → low-noise 3.3 V LDO |
| **Connectors** | `Molex Micro-Fit 3.0 (43650-0400)`, `USB-C`, `SMA` | 4-pin vehicle harness (`+12V`, `CANH`, `CANL`, `GND`), bench USB-C, external active GNSS puck |

### 4-Layer PCB Stackup
* **`F.Cu` (Top):** Components, 50 Ω GNSS RF feed, tight buck converter pours, USB & CAN differential pairs
* **`In1.Cu` (Inner 1):** Solid unbroken `GND` reference plane
* **`In2.Cu` (Inner 2):** Split `+3V3` and `+5V` power zones
* **`B.Cu` (Bottom):** Minimal overflow routing

---

## Telemetry & Signal Processing Pipeline

Because the PCB has not yet been fabricated, `telemetry/1_simulate_node.py` generates a hardware-faithful MicroSD log (`200 Hz` IMU, `20 Hz` GNSS, `50 Hz` CAN) for two contrasting laps around **Spa-Francorchamps (7,004 m)** — **Lap 1 (Conservative)** vs. **Lap 2 (Attack / Trail-Braking)** — complete with `-3.0°` roll / `+4.5°` pitch PCB mounting tilt, `+0.35 °/s` gyro bias, and `38 Hz` / `72 Hz` chassis vibration harmonics.

### Signal Conditioning (`2_preprocess.py`)
1. **Static Tilt Calibration:** Estimates the 3D PCB roll/pitch rotation matrix from stationary pit-lane gravity readings and zeros out gyro bias.
2. **Zero-Phase Low-Pass Filtering:** 4th-order Butterworth filter (`6 Hz` cutoff via `scipy.signal.filtfilt`) removes chassis vibration with **0 ms phase lag** so braking points remain unshifted.
3. **20 Hz GNSS Projection & Smoothing:** Projects `(lat, lon)` to local meters, smooths 20 Hz GPS jitter with a Savitzky-Golay filter, and cubic-interpolates to the 200 Hz master timeline.
4. **Distance-Domain Resampling:** Detects Start/Finish crossings via 2D line-segment intersection and resamples both laps onto a shared **1-meter distance grid ($s \in [0, 7004]\text{ m}$)**.

---

## Spa-Francorchamps Analysis Results

| Metric | Lap 1 (Conservative) | Lap 2 (Attack / Trail-Braking) | Delta |
| :--- | :---: | :---: | :---: |
| **Lap Time** | `148.05 s` | `136.44 s` | **`-11.61 s`** |
| **Top Speed (Kemmel Straight)** | `301.0 km/h` | `310.5 km/h` | `+9.5 km/h` |
| **Peak Combined Acceleration** | `2.79 g` | `3.41 g` | `+0.62 g` |
| **Pouhon $v_{\min}$** | `146.6 km/h` | `163.3 km/h` | `+16.7 km/h` |
| **Blanchimont $v_{\min}$** | `258.9 km/h` | `269.8 km/h` | `+10.9 km/h` |

### GPS Speed Map, Braking Points, Brake Release & Apexes
![Spa-Francorchamps Track Map](telemetry/plots/3_spa_track_map.png)

### G-G Friction Circle Diagram
![G-G Diagram](telemetry/plots/2_gg_diagram.png)

### Multi-Lap Speed, Throttle & Brake Telemetry
![Lap Comparison Telemetry](telemetry/plots/4_lap_comparison_telemetry.png)

---

## Repository Structure

```text
├── fun.kicad_sch / fun.kicad_pcb / fun.kicad_pro   # KiCad 4-layer hardware design
├── telemetry board.png                             # 3D PCB render
├── requirements.txt                                # Python dependencies
└── telemetry/
    ├── 1_simulate_node.py                          # Spa-Francorchamps PCB telemetry simulator
    ├── 2_preprocess.py                             # Tilt calibration, Butterworth filter, 1 m distance sync
    ├── 3_dynamics_analysis.py                      # Braking points, trail-braking, apexes, v_min, Δt
    ├── 4_visualize.py                              # White-theme telemetry charts
    ├── run_pipeline.py                             # One-click end-to-end runner
    ├── data/                                       # Corner comparison summary & track metadata
    └── plots/                                      # Generated telemetry figures
```

---

## Quick Start

```bash
pip install -r requirements.txt
python telemetry/run_pipeline.py
```

This regenerates the 200 Hz simulated SD-card log, runs tilt calibration + Butterworth filtering, prints the Spa-Francorchamps corner-by-corner comparison table, and saves all plots to `telemetry/plots/`.

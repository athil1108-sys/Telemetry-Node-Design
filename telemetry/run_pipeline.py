"""
run_pipeline.py
---------------
One-click end-to-end runner for the Spa-Francorchamps GPS/IMU/CAN Telemetry Pipeline:
  1. Simulate PCB SD-card log (200 Hz ICM-20602 + 20 Hz MAX-M10S + 50 Hz CAN)
  2. Preprocess (Static tilt calibration + 6 Hz zero-phase Butterworth + 1 m distance resampling)
  3. Analyze vehicle dynamics (Braking points, trail-braking, apexes, v_min, lap delta)
  4. Generate F1/MoTeC dark-mode telemetry dashboards
"""

import importlib.util
import os


def run_step(filename: str, func_name: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(filename[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"\n{'#' * 72}\n# Running {filename}\n{'#' * 72}")
    getattr(mod, func_name)()


if __name__ == "__main__":
    run_step("1_simulate_node.py", "simulate_pcb_session")
    run_step("2_preprocess.py", "run_preprocessing")
    run_step("3_dynamics_analysis.py", "run_analysis")
    run_step("4_visualize.py", "run_visualizations")
    print("\nPipeline complete! Check telemetry/data/ and telemetry/plots/.")

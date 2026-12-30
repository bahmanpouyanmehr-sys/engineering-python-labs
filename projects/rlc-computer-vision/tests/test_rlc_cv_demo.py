"""Regression tests for the paired RLC computer-vision demonstration.

Run from the repository root:
    python -m unittest discover -s projects/rlc-computer-vision/tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Make the sibling demo module importable when unittest starts in this folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from rlc_cv_demo import (  # noqa: E402
    PlotCalibration,
    RLCParameters,
    analytical_response,
    render_calibrated_chart,
    recover_red_trace,
)


class RLCModelTests(unittest.TestCase):
    def setUp(self):
        self.parameters = RLCParameters()

    def test_initial_voltage_matches_initial_condition(self):
        voltage, *_ = analytical_response(np.array([0.0]), self.parameters)
        self.assertAlmostEqual(float(voltage[0]), self.parameters.initial_voltage_v)

    def test_initial_slope_is_approximately_zero(self):
        step = 1e-8
        voltage, *_ = analytical_response(np.array([0.0, step]), self.parameters)
        slope = (voltage[1] - voltage[0]) / step
        self.assertAlmostEqual(float(slope), 0.0, delta=0.5)

    def test_rejects_non_positive_component_values(self):
        invalid = RLCParameters(resistance_ohm=0.0)
        with self.assertRaises(ValueError):
            analytical_response(np.array([0.0, 1e-3]), invalid)

    def test_rejects_critically_damped_or_overdamped_case(self):
        # For L=10 mH and C=10 uF, critical resistance is about 63.25 ohm.
        invalid = RLCParameters(resistance_ohm=100.0)
        with self.assertRaises(ValueError):
            analytical_response(np.array([0.0, 1e-3]), invalid)


class ImageRecoveryTests(unittest.TestCase):
    def test_calibrated_png_recovery_has_bounded_rmse(self):
        parameters = RLCParameters()
        calibration = PlotCalibration()
        time_s = np.linspace(0.0, calibration.duration_s, 1501)
        voltage_v, *_ = analytical_response(time_s, parameters)

        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "rlc_test.png"
            render_calibrated_chart(time_s, voltage_v, image_path, calibration)
            recovered_time, recovered_voltage = recover_red_trace(
                image_path, calibration
            )

        expected, *_ = analytical_response(recovered_time, parameters)
        rmse = float(np.sqrt(np.mean((recovered_voltage - expected) ** 2)))
        self.assertGreater(recovered_time.size, 500)
        self.assertLess(rmse, 0.08)


if __name__ == "__main__":
    unittest.main()

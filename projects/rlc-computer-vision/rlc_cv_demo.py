"""RLC transient simulation and calibrated-image curve recovery.

This is a computer-vision proof of concept: it recovers a known red trace
from a chart rendered by this script. It is not a general chart reader and
the simulated samples are not real ATmega32 measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class RLCParameters:
    resistance_ohm: float = 20.0
    inductance_h: float = 10e-3
    capacitance_f: float = 10e-6
    initial_voltage_v: float = 5.0


@dataclass(frozen=True)
class PlotCalibration:
    width_px: int = 1000
    height_px: int = 600
    x_left: int = 100
    x_right: int = 940
    y_top: int = 60
    y_bottom: int = 500
    voltage_min_v: float = -2.5
    voltage_max_v: float = 5.5
    duration_s: float = 15e-3


def analytical_response(
    time_s: np.ndarray, parameters: RLCParameters
) -> tuple[np.ndarray, float, float, float]:
    """Return capacitor voltage, alpha, omega_0 and damped frequency."""
    r = parameters.resistance_ohm
    inductance = parameters.inductance_h
    capacitance = parameters.capacitance_f

    if min(r, inductance, capacitance) <= 0:
        raise ValueError("R, L and C must all be positive.")

    alpha = r / (2.0 * inductance)
    omega_0 = 1.0 / np.sqrt(inductance * capacitance)
    if alpha >= omega_0:
        raise ValueError("This demonstration requires an underdamped RLC circuit.")

    omega_d = np.sqrt(omega_0**2 - alpha**2)
    v0 = parameters.initial_voltage_v
    voltage = v0 * np.exp(-alpha * time_s) * (
        np.cos(omega_d * time_s)
        + (alpha / omega_d) * np.sin(omega_d * time_s)
    )
    return voltage, alpha, omega_0, omega_d


def render_calibrated_chart(
    time_s: np.ndarray,
    voltage_v: np.ndarray,
    output_path: Path,
    calibration: PlotCalibration,
) -> None:
    """Render a deterministic RGB chart with a red waveform."""
    c = calibration
    image = Image.new("RGB", (c.width_px, c.height_px), "white")
    draw = ImageDraw.Draw(image)

    grid = (220, 220, 220)
    axis = (35, 35, 35)
    trace = (220, 25, 35)

    for index in range(6):
        x = round(c.x_left + index * (c.x_right - c.x_left) / 5)
        draw.line((x, c.y_top, x, c.y_bottom), fill=grid, width=1)
    for index in range(5):
        y = round(c.y_top + index * (c.y_bottom - c.y_top) / 4)
        draw.line((c.x_left, y, c.x_right, y), fill=grid, width=1)

    draw.line((c.x_left, c.y_top, c.x_left, c.y_bottom), fill=axis, width=2)
    draw.line((c.x_right, c.y_top, c.x_right, c.y_bottom), fill=axis, width=2)
    draw.line((c.x_left, c.y_bottom, c.x_right, c.y_bottom), fill=axis, width=2)
    draw.line((c.x_left, c.y_top, c.x_right, c.y_top), fill=axis, width=2)

    x_pixels = np.rint(
        c.x_left + (time_s / c.duration_s) * (c.x_right - c.x_left)
    ).astype(int)
    y_pixels = np.rint(
        c.y_bottom
        - ((voltage_v - c.voltage_min_v)
           / (c.voltage_max_v - c.voltage_min_v))
        * (c.y_bottom - c.y_top)
    ).astype(int)

    points = list(zip(x_pixels.tolist(), y_pixels.tolist()))
    draw.line(points, fill=trace, width=3)
    image.save(output_path)


def recover_red_trace(
    image_path: Path, calibration: PlotCalibration
) -> tuple[np.ndarray, np.ndarray]:
    """Segment red pixels and map image coordinates back to seconds/volts."""
    c = calibration
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    red = rgb[:, :, 0].astype(float)
    green = rgb[:, :, 1].astype(float)
    blue = rgb[:, :, 2].astype(float)

    mask = (
        (red > 150)
        & (red > 1.5 * green)
        & (red > 1.5 * blue)
    )

    rows, columns = np.nonzero(mask)
    inside = (
        (columns >= c.x_left)
        & (columns <= c.x_right)
        & (rows >= c.y_top)
        & (rows <= c.y_bottom)
    )
    rows = rows[inside]
    columns = columns[inside]
    if rows.size == 0:
        raise RuntimeError("No red trace pixels found in the chart image.")

    time_recovered = (
        (columns - c.x_left) / (c.x_right - c.x_left)
    ) * c.duration_s
    voltage_recovered = c.voltage_min_v + (
        (c.y_bottom - rows) / (c.y_bottom - c.y_top)
    ) * (c.voltage_max_v - c.voltage_min_v)

    order = np.argsort(time_recovered, kind="stable")
    return time_recovered[order], voltage_recovered[order]


def run_demo(output_directory: Path | str = ".") -> float:
    """Run simulation, image recovery, RMSE calculation and comparison plot."""
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    parameters = RLCParameters()
    calibration = PlotCalibration()
    time_s = np.linspace(0.0, calibration.duration_s, 1501)
    voltage_v, alpha, omega_0, omega_d = analytical_response(time_s, parameters)

    image_path = output_dir / "rlc_signal_cv.png"
    render_calibrated_chart(time_s, voltage_v, image_path, calibration)

    recovered_time, recovered_voltage = recover_red_trace(image_path, calibration)
    analytical_at_recovered_times, _, _, _ = analytical_response(
        recovered_time, parameters
    )
    rmse_v = float(
        np.sqrt(np.mean((recovered_voltage - analytical_at_recovered_times) ** 2))
    )

    figure_path = output_dir / "rlc_cv_comparison.png"
    plt.figure(figsize=(10, 5.5))
    plt.plot(time_s * 1e3, voltage_v, label="Analytical response", linewidth=1.8)
    plt.scatter(
        recovered_time * 1e3,
        recovered_voltage,
        label="Recovered from PNG",
        s=5,
        color="red",
    )
    plt.grid(True)
    plt.xlabel("Time (ms)")
    plt.ylabel("Capacitor voltage (V)")
    plt.title("RLC response: analytical signal vs image-recovered trace")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=150)
    plt.close()

    print(
        f"RLC: R={parameters.resistance_ohm:g} ohm, "
        f"L={parameters.inductance_h:g} H, "
        f"C={parameters.capacitance_f:g} F"
    )
    print(f"alpha={alpha:.2f} 1/s, omega0={omega_0:.2f} rad/s, "
          f"omega_d={omega_d:.2f} rad/s")
    print(f"Recovered pixels: {recovered_time.size}")
    print(f"Image-recovery RMSE: {rmse_v:.5f} V")
    print(f"Saved chart: {image_path}")
    print(f"Saved comparison: {figure_path}")
    return rmse_v


if __name__ == "__main__":
    run_demo()

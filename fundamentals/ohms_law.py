"""Ohm's law exercise: calculate voltage, current, and resistance.

Run:
    python3 fundamentals/ohms_law.py

All quantities use SI units: volts (V), amperes (A), and ohms (Ω).
"""


def voltage(current_a: float, resistance_ohm: float) -> float:
    """Return voltage in volts using V = I * R."""
    if current_a < 0 or resistance_ohm < 0:
        raise ValueError("Current and resistance must not be negative.")
    return current_a * resistance_ohm


def current(voltage_v: float, resistance_ohm: float) -> float:
    """Return current in amperes using I = V / R."""
    if voltage_v < 0 or resistance_ohm <= 0:
        raise ValueError("Voltage must be non-negative and resistance positive.")
    return voltage_v / resistance_ohm


def resistance(voltage_v: float, current_a: float) -> float:
    """Return resistance in ohms using R = V / I."""
    if voltage_v < 0 or current_a <= 0:
        raise ValueError("Voltage must be non-negative and current positive.")
    return voltage_v / current_a


def main() -> None:
    """Run a small, reproducible example and basic checks."""
    v = voltage(current_a=0.5, resistance_ohm=24.0)
    i = current(voltage_v=12.0, resistance_ohm=24.0)
    r = resistance(voltage_v=12.0, current_a=0.5)

    assert abs(v - 12.0) < 1e-12
    assert abs(i - 0.5) < 1e-12
    assert abs(r - 24.0) < 1e-12

    print(f"Voltage:    {v:.2f} V")
    print(f"Current:    {i:.2f} A")
    print(f"Resistance: {r:.2f} Ω")


if __name__ == "__main__":
    main()

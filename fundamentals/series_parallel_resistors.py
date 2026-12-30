"""Series and parallel resistor calculations.

Run:
    python3 fundamentals/series_parallel_resistors.py

Resistance values are in ohms (Ω).
"""


def equivalent_series(resistances_ohm: list[float]) -> float:
    """Return equivalent resistance for resistors connected in series."""
    if not resistances_ohm:
        raise ValueError("Provide at least one resistor.")
    if any(value <= 0 for value in resistances_ohm):
        raise ValueError("All resistances must be positive.")
    return sum(resistances_ohm)


def equivalent_parallel(resistances_ohm: list[float]) -> float:
    """Return equivalent resistance for resistors connected in parallel."""
    if not resistances_ohm:
        raise ValueError("Provide at least one resistor.")
    if any(value <= 0 for value in resistances_ohm):
        raise ValueError("All resistances must be positive.")
    return 1.0 / sum(1.0 / value for value in resistances_ohm)


def main() -> None:
    resistors = [100.0, 220.0, 330.0]
    series_ohm = equivalent_series(resistors)
    parallel_ohm = equivalent_parallel(resistors)

    assert abs(series_ohm - 650.0) < 1e-12
    assert 0 < parallel_ohm < min(resistors)

    print(f"Resistors: {resistors} Ω")
    print(f"Series equivalent:   {series_ohm:.2f} Ω")
    print(f"Parallel equivalent: {parallel_ohm:.2f} Ω")


if __name__ == "__main__":
    main()

"""Finite-difference derivatives: a small numerical-computing lab.

Run:
    python 02-numerical-computing/finite_difference_derivative.py

The example estimates the derivative of f(x) = x**2 at x = 3.
"""

from collections.abc import Callable


def forward_difference(
    function: Callable[[float], float], x: float, step: float = 1e-5
) -> float:
    """Estimate f'(x) using the forward-difference formula."""
    if step <= 0:
        raise ValueError("step must be greater than zero")
    return (function(x + step) - function(x)) / step


def central_difference(
    function: Callable[[float], float], x: float, step: float = 1e-5
) -> float:
    """Estimate f'(x) using the central-difference formula."""
    if step <= 0:
        raise ValueError("step must be greater than zero")
    return (function(x + step) - function(x - step)) / (2 * step)


def main() -> None:
    function = lambda value: value**2
    point = 3.0
    exact_derivative = 2 * point

    forward = forward_difference(function, point)
    central = central_difference(function, point)

    print(f"Function: f(x) = x^2")
    print(f"Evaluation point: x = {point}")
    print(f"Exact derivative: {exact_derivative:.8f}")
    print(f"Forward difference: {forward:.8f}")
    print(f"Central difference: {central:.8f}")
    print(f"Central absolute error: {abs(central - exact_derivative):.3e}")


if __name__ == "__main__":
    main()

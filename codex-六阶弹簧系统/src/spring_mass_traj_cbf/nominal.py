"""同一名义 I/O 线性化控制；三个方法都使用它。"""

from __future__ import annotations

import numpy as np

from .dynamics import SpringMassModel


def nominal_control(model: SpringMassModel, state: np.ndarray, target_y: float, pole: float, input_limit: float) -> float:
    r"""Pole placement for \(e^{(6)}+a_5e^{(5)}+...+a_0e=0\), then clip to actuator bounds."""
    A, B, cy = model.A, model.B, model.cy
    derivatives = model.output_derivatives(state, count=6)
    error = derivatives.copy()
    error[0] -= target_y
    # (s+pole)^6 gives the desired output-error polynomial.
    a5_to_a0 = np.poly1d([1.0, pole]) ** 6
    virtual = -float(np.asarray(a5_to_a0.coeffs[1:]) @ error[::-1])
    # The prior line uses descending coefficients paired with e^5...e^0.
    ca6 = float(cy @ np.linalg.matrix_power(A, 6) @ state)
    decoupling = float(cy @ np.linalg.matrix_power(A, 5) @ B)
    return float(np.clip((virtual - ca6) / decoupling, -input_limit, input_limit))

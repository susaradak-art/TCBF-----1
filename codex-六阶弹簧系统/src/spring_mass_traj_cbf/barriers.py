"""六阶弹簧–质量系统的 h、HOCBF 递归量与安全不等式。"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .dynamics import SpringMassModel


def h_derivatives(model: SpringMassModel, state: np.ndarray, control: float, safe_z3: float) -> np.ndarray:
    r"""Return \(h,h^{(1)},...,h^{(6)}\); the input appears only in the last item."""
    A, B = model.A, model.B
    ch = np.array([0, 0, -1, 0, 0, 0], dtype=float)
    x = np.asarray(state, dtype=float)
    values = [float(ch @ x + safe_z3)]
    for power in range(1, 7):
        values.append(float(ch @ np.linalg.matrix_power(A, power) @ x + (ch @ np.linalg.matrix_power(A, power - 1) @ B) * control))
    return np.asarray(values)


def hocbf_coefficients(gains: Iterable[float]) -> np.ndarray:
    r"""Return coefficients \(b_0,...,b_6\) of \(\prod_i(D+k_i)h\)."""
    # np.poly(-gains) gives descending powers; reverse to align h^(0)...h^(6).
    return np.poly(-np.asarray(list(gains), dtype=float))[::-1]


def hocbf_value_from_h_derivatives(hds: np.ndarray, gains: Iterable[float]) -> float:
    r"""Evaluate the final six-layer HOCBF expression \(\psi_6\)."""
    return float(hocbf_coefficients(gains) @ np.asarray(hds, dtype=float))


def nested_hocbf_values(hds: np.ndarray, gains: Iterable[float]) -> np.ndarray:
    r"""Compute \(\psi_0,...,\psi_5\) from h derivatives at one state.

    This explicit record is required because the HOCBF theorem assumes the
    initial state belongs to every nested safe set, not only h>=0.
    """
    hds = np.asarray(hds, dtype=float)
    gains = list(gains)
    psi = [hds[0]]
    # psi_i is a linear combination of h^(0)...h^(i). Build coefficients
    # recursively, then evaluate at the supplied derivatives.
    coeff = np.array([1.0])
    for i in range(5):
        coeff = np.concatenate(([gains[i] * coeff[0]], coeff[1:] * gains[i] + coeff[:-1], [coeff[-1]]))
        psi.append(float(coeff @ hds[: i + 2]))
    return np.asarray(psi)


def trajectory_barrier(y0: np.ndarray, gamma: float, safe_z3: float) -> np.ndarray:
    """Evaluate the one-layer Traj-CBF residual gamma*(safe-y)-y_dot."""
    return gamma * (safe_z3 - y0[0]) - y0[1]

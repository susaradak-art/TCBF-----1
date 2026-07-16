"""11 次输出多项式及六阶 trajectory-realization map。

本文件是新增的 Traj-CBF 实现核心。它不调用 TTCBF 的 Taylor 预测；输出
z3 的多项式由逆动力学精确映射为完整弹簧状态和输入。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PolynomialBasis:
    r"""归一化时间 \(s=\tau/T_h\) 上的 11 次多项式导数基函数。"""

    degree: int
    horizon: float = 1.0

    def matrix(self, times: np.ndarray, derivative: int = 0) -> np.ndarray:
        times = np.asarray(times, dtype=float).reshape(-1)
        result = np.zeros((times.size, self.degree + 1), dtype=float)
        for i in range(derivative, self.degree + 1):
            # The factor T_h^{-derivative} keeps c_i dimensionally scaled and
            # follows the prescribed y=sum c_i*(tau/T_h)^i parameterization.
            result[:, i] = (
                math.factorial(i) / math.factorial(i - derivative)
                * (times / self.horizon) ** (i - derivative)
                / self.horizon ** derivative
            )
        return result

    def coefficients_from_initial_derivatives(self, derivatives: np.ndarray, free: np.ndarray) -> np.ndarray:
        """Set c0...c5 from y^(0)...y^(5)(0), leaving c6...c11 as free variables."""
        derivatives = np.asarray(derivatives, dtype=float)
        free = np.asarray(free, dtype=float)
        if derivatives.shape != (6,) or free.shape != (self.degree - 5,):
            raise ValueError("expected six initial derivatives and degree-5 free coefficients")
        coeff = np.zeros(self.degree + 1, dtype=float)
        coeff[:6] = derivatives * np.array([self.horizon ** i / math.factorial(i) for i in range(6)], dtype=float)
        coeff[6:] = free
        return coeff


def output_and_input(coeff: np.ndarray, times: np.ndarray, horizon: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return y^(0)...y^(6) and u=3y''+4/5y''''+1/25y'''''' at time samples."""
    basis = PolynomialBasis(degree=len(coeff) - 1, horizon=horizon)
    derivatives = np.vstack([basis.matrix(times, d) @ coeff for d in range(7)])
    u = 3.0 * derivatives[2] + 0.8 * derivatives[4] + 0.04 * derivatives[6]
    return derivatives, u


def realized_state_from_output_derivatives(derivatives: np.ndarray) -> np.ndarray:
    """Map rows y...y^(5) to [z1,z2,z3,dz1,dz2,dz3]."""
    y, d1, d2, d3, d4, d5 = np.asarray(derivatives, dtype=float)[:6]
    return np.array(
        [y + 0.6 * d2 + 0.04 * d4,
         y + 0.2 * d2,
         y,
         d1 + 0.6 * d3 + 0.04 * d5,
         d1 + 0.2 * d3,
         d1],
        dtype=float,
    )

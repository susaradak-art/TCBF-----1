"""三级串联弹簧–质量系统和统一的实际 ODE RK4 执行器。

本文件是本实验新增实现。状态使用 TTCBF 论文/参考代码中的平衡点偏移坐标，
但没有复用其 TTCBF 控制器代码。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class SpringMassModel:
    """单位质量、相同刚度的三级串联弹簧–质量线性模型。"""

    stiffness: float = 5.0

    @property
    def A(self) -> np.ndarray:
        k = self.stiffness
        return np.array(
            [[0, 0, 0, 1, 0, 0],
             [0, 0, 0, 0, 1, 0],
             [0, 0, 0, 0, 0, 1],
             [-k, k, 0, 0, 0, 0],
             [k, -2 * k, k, 0, 0, 0],
             [0, k, -k, 0, 0, 0]],
            dtype=float,
        )

    @property
    def B(self) -> np.ndarray:
        return np.array([0, 0, 0, 1, 0, 0], dtype=float)

    @property
    def cy(self) -> np.ndarray:
        return np.array([0, 0, 1, 0, 0, 0], dtype=float)

    def derivative(self, state: np.ndarray, control: float) -> np.ndarray:
        r"""Return \(\dot z=Az+Bu\) in offset coordinates."""
        return self.A @ np.asarray(state, dtype=float) + self.B * float(control)

    def acceleration(self, state: np.ndarray, control: float) -> np.ndarray:
        """Return the three physical accelerations for the stopping criterion."""
        return self.derivative(state, control)[3:]

    def output_derivatives(self, state: np.ndarray, count: int = 6) -> np.ndarray:
        r"""Return \(y,y^{(1)},...,y^{(count-1)}\) before the input appears."""
        powers = np.asarray(state, dtype=float)
        values = []
        for _ in range(count):
            values.append(float(self.cy @ powers))
            powers = self.A @ powers
        return np.asarray(values)


def rk4_step(
    model: SpringMassModel,
    state: np.ndarray,
    time: float,
    step: float,
    control_at: Callable[[float], float],
) -> np.ndarray:
    """Integrate one real ODE step, reevaluating a time-varying input at all RK4 stages."""
    # Important comparison rule: polynomial Traj-CBF inputs are not replaced by
    # u(0) during the ODE step. HOCBF-QP simply supplies a constant function.
    f = lambda x, t: model.derivative(x, control_at(t))
    k1 = f(state, time)
    k2 = f(state + 0.5 * step * k1, time + 0.5 * step)
    k3 = f(state + 0.5 * step * k2, time + 0.5 * step)
    k4 = f(state + step * k3, time + step)
    return state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

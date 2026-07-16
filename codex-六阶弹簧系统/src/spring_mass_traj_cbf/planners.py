"""Traj-CBF、同参数 Horizon-HOCBF 和点式 HOCBF-QP 控制器。

新增实现的比较守则：前两者共用同一个 11 次多项式和二次代价，代码中只有
safe_expression() 不同；因此主对比只改变安全约束。点式 QP 单列为工程基线。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Literal

import cvxpy as cp
import numpy as np
from numpy.polynomial import Polynomial

from .barriers import hocbf_coefficients, hocbf_value_from_h_derivatives, h_derivatives, nested_hocbf_values
from .dynamics import SpringMassModel
from .trajectory import PolynomialBasis, output_and_input


@dataclass
class PlanResult:
    """One receding-horizon solve result and its time-varying input polynomial."""

    success: bool
    status: str
    coefficients: np.ndarray | None
    elapsed_seconds: float
    min_safety_residual: float = float("nan")
    constant_input: float | None = None
    horizon: float = 1.0
    # 新增：仅 HOCBF-QP-SLACK 使用；硬约束与 Traj-CBF 恒为零。
    slack: float = 0.0

    def control(self, local_time: float) -> float:
        if self.coefficients is None:
            raise RuntimeError("no control exists for an unsuccessful plan")
        _, u = output_and_input(self.coefficients, np.array([local_time]), horizon=self.horizon)
        return float(u[0])


class HorizonPolynomialPlanner:
    """Shared trajectory-QP core for the fair Traj-CBF/Horizon-HOCBF comparison."""

    def __init__(
        self,
        kind: Literal["traj_cbf", "hocbf"],
        model: SpringMassModel,
        config: dict,
        hocbf_gains: list[float] | None = None,
    ) -> None:
        self.kind = kind
        self.model = model
        self.config = config
        self.horizon = float(config["trajectory"]["horizon"])
        self.degree = int(config["trajectory"]["degree"])
        self.base_times = np.linspace(0.0, self.horizon, int(config["trajectory"]["collocation_count"]))
        self.times = self.base_times.copy()
        self.basis = PolynomialBasis(self.degree, self.horizon)
        self.hocbf_gains = hocbf_gains
        self._build_problem()

    def _build_problem(self) -> None:
        nfree = self.degree - 5
        self.free = cp.Variable(nfree, name=f"free_{self.kind}")
        self.initial_derivatives = cp.Parameter(6, name=f"initial_derivatives_{self.kind}")
        self.nominal_input = cp.Parameter(name=f"nominal_input_{self.kind}")
        # This affine construction makes the first six output derivatives at tau=0
        # exactly match the current real ODE state for both main methods.
        prefix = np.zeros((self.degree + 1, 6), dtype=float)
        prefix[np.arange(6), np.arange(6)] = 1.0 / np.array([math.factorial(i) for i in range(6)])
        coeff = prefix @ self.initial_derivatives
        coeff = cp.hstack([coeff[:6], self.free])
        self.coeff_expression = coeff

        deriv = [self.basis.matrix(self.times, d) @ coeff for d in range(7)]
        self.deriv_expression = deriv
        u = 3.0 * deriv[2] + 0.8 * deriv[4] + 0.04 * deriv[6]
        safe = self._safe_expression(deriv)
        tr = self.config["trajectory"]
        terminal = [self.basis.matrix(np.array([self.horizon]), d) @ coeff for d in range(6)]
        # 新增：论文复现实验的目标在安全边界内侧；旧边界实验未配置时
        # 回退至 safe_z3，保持其原有行为不变。
        desired_z3 = float(self.config["physics"].get("desired_z3", self.config["physics"]["safe_z3"]))
        target = [desired_z3, 0.0, 0.0, 0.0, 0.0, 0.0]
        terminal_cost = sum(float(w) * cp.sum_squares(term - reference) for w, term, reference in zip(tr["terminal_weights"], terminal, target))
        # Identical task/smoothness objective in both planners. The only changed
        # expression is the final safety inequality returned above.
        objective = (
            float(tr["position_weight"]) * cp.sum_squares(deriv[0] - target[0]) / self.times.size
            + float(tr["input_tracking_weight"]) * cp.sum_squares(u - self.nominal_input) / self.times.size
            + terminal_cost
        )
        limit = float(self.config["physics"]["input_limit"])
        self.problem = cp.Problem(cp.Minimize(objective), [u >= -limit, u <= limit, safe >= 0.0])
        self.safety_expression = safe

    def _safe_expression(self, deriv: list[cp.Expression]) -> cp.Expression:
        safe_z3 = float(self.config["physics"]["safe_z3"])
        if self.kind == "traj_cbf":
            return float(self.config["trajectory"]["gamma"]) * (safe_z3 - deriv[0]) - deriv[1]
        if self.hocbf_gains is None:
            raise ValueError("HOCBF planner requires six gains")
        h_derivs = [safe_z3 - deriv[0]] + [-deriv[i] for i in range(1, 7)]
        # 新增：k=5 的六层递归会使同一个 psi_6 线性行的系数达到 O(5^6)。
        # 除以严格正的 L1 尺度不改变 ``psi_6>=0`` 的可行集合，只消除 QP 的
        # 量纲/条件数放大；日志和验收仍保留未缩放的真实 psi_6。
        weights = hocbf_coefficients(self.hocbf_gains)
        scale = max(1.0, float(np.sum(np.abs(weights))))
        return sum(float(a) * item for a, item in zip(weights, h_derivs)) / scale

    def plan(self, state: np.ndarray, nominal_input: float) -> PlanResult:
        # 新增：每个 MPC 时刻都从相同的基础节点开始。上一次的切平面不能泄漏
        # 到下一次问题，否则两个实际状态对应的约束集合会不一致。
        candidate_times = self.base_times.copy()
        if not np.array_equal(self.times, candidate_times):
            self.times = candidate_times
            self._build_problem()
        started = perf_counter()
        for refinement in range(int(self.config["trajectory"]["max_constraint_refinements"]) + 1):
            # The base 1 ms grid is built once in __init__ and reused at every
            # MPC update. Rebuild only after an actual dense-check violation.
            if refinement > 0:
                self.times = np.unique(candidate_times)
                self._build_problem()
            self.initial_derivatives.value = self.model.output_derivatives(state, count=6)
            self.nominal_input.value = float(nominal_input)
            try:
                solver_name = str(self.config["solver"].get("trajectory_solver", "CLARABEL")).upper()
                if solver_name == "CLARABEL":
                    # This only changes numerical QP backend: both main methods
                    # still share it, so the fair-comparison constraint set stays identical.
                    tolerance = float(self.config["solver"].get("clarabel_tolerance", 1e-9))
                    self.problem.solve(solver=cp.CLARABEL, warm_start=True, tol_gap_abs=tolerance, tol_gap_rel=tolerance, tol_feas=tolerance)
                elif solver_name == "OSQP":
                    self.problem.solve(solver=cp.OSQP, warm_start=True, eps_abs=float(self.config["solver"]["eps_abs"]), eps_rel=float(self.config["solver"]["eps_rel"]), max_iter=int(self.config["solver"]["max_iter"]), polishing=True)
                else:
                    raise ValueError(f"unsupported trajectory_solver={solver_name}")
            except cp.SolverError as exc:
                return PlanResult(False, f"SOLVER_ERROR:{exc}", None, perf_counter() - started)
            if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or self.free.value is None:
                return PlanResult(False, str(self.problem.status), None, perf_counter() - started)
            coefficients = self.basis.coefficients_from_initial_derivatives(self.initial_derivatives.value, np.asarray(self.free.value).reshape(-1))
            # 新增：输入 u 是 9 次多项式，TCBF/HOCBF 残差都是至多 11 次
            # 多项式。直接检查其导数根和端点，得到连续时间全局极值；这比
            # 1001 个等距采样点更准确，也避免把大网格带入每一个滚动 QP。
            input_times, inputs, safety_times, safety = self._exact_constraint_extrema(coefficients)
            limit = float(self.config["physics"]["input_limit"])
            tolerance = float(self.config["solver"]["continuous_constraint_tolerance"])
            input_violation = np.abs(inputs) - limit
            worst_input = int(np.argmax(input_violation))
            worst_safety = int(np.argmin(safety))
            # 将真正极值处的同一条线性硬约束补回 QP。没有惩罚、slack、
            # 过滤器或安全集合修改；这是约束节点生成，不是二次优化迭代。
            if input_violation[worst_input] <= tolerance and safety[worst_safety] >= -tolerance:
                return PlanResult(True, str(self.problem.status), coefficients, perf_counter() - started, float(np.min(safety)), horizon=self.horizon)
            if refinement == int(self.config["trajectory"]["max_constraint_refinements"]):
                return PlanResult(False, "CONTINUOUS_CONSTRAINT_VIOLATION", None, perf_counter() - started, float(np.min(safety)))
            # 同一候选上可能有多个越界极值。一次性加入全部违反点，避免只补
            # “最坏一个”而在相邻滚动时刻反复重建 QP。
            additions = np.concatenate((
                input_times[input_violation > tolerance],
                safety_times[safety < -tolerance],
            ))
            if additions.size == 0:
                raise AssertionError("a reported constraint violation must provide a cut point")
            candidate_times = np.unique(np.concatenate([candidate_times, additions]))
        raise AssertionError("unreachable")

    def _exact_constraint_extrema(
        self, coefficients: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return endpoint/extremum values of the two existing hard constraints.

        ``coefficients`` are ascending powers of normalized time ``s=t/T_h``.
        A polynomial can attain its extrema on [0, 1] only at an endpoint or
        at a real root of its derivative. Thus these finite sets certify the
        input and selected CBF residual over the whole horizon, subject only
        to numerical root accuracy.
        """
        y = Polynomial(np.asarray(coefficients, dtype=float))
        t_scale = self.horizon
        physical_derivatives = [y.deriv(order) / t_scale ** order for order in range(7)]
        input_poly = 3.0 * physical_derivatives[2] + 0.8 * physical_derivatives[4] + 0.04 * physical_derivatives[6]
        if self.kind == "traj_cbf":
            safety_poly = (
                float(self.config["trajectory"]["gamma"])
                * (float(self.config["physics"]["safe_z3"]) - physical_derivatives[0])
                - physical_derivatives[1]
            )
        else:
            if self.hocbf_gains is None:
                raise ValueError("HOCBF planner requires six gains")
            h_polys = [float(self.config["physics"]["safe_z3"]) - physical_derivatives[0]]
            h_polys.extend(-physical_derivatives[order] for order in range(1, 7))
            safety_poly = sum(
                (weight * polynomial for weight, polynomial in zip(hocbf_coefficients(self.hocbf_gains), h_polys)),
                Polynomial([0.0]),
            )
        input_s = self._unit_interval_extrema(input_poly)
        safety_s = self._unit_interval_extrema(safety_poly)
        return (
            input_s * t_scale,
            input_poly(input_s),
            safety_s * t_scale,
            safety_poly(safety_s),
        )

    @staticmethod
    def _unit_interval_extrema(polynomial: Polynomial) -> np.ndarray:
        """Return [0, 1] plus all numerically real derivative roots in it."""
        roots = polynomial.deriv().roots()
        real_roots = roots.real[np.abs(roots.imag) <= 1e-9]
        in_interval = real_roots[(real_roots >= -1e-10) & (real_roots <= 1.0 + 1e-10)]
        return np.unique(np.clip(np.concatenate(([0.0, 1.0], in_interval)), 0.0, 1.0))

class PointwiseHOCBFQP:
    """Analytic 1D projection form of min (u-u_nom)^2 under HOCBF/input halfspaces."""

    def __init__(self, model: SpringMassModel, config: dict, gains: list[float], slack_weight: float | None = None) -> None:
        self.model, self.config, self.gains = model, config, gains
        # 新增：None 表示严格 HOCBF-QP；正权重才启用安全 slack。
        self.slack_weight = slack_weight

    def plan(self, state: np.ndarray, nominal_input: float) -> PlanResult:
        started = perf_counter()
        safe_z3 = float(self.config["physics"]["safe_z3"])
        # psi_6 is affine in u. Obtain its slope from two exact evaluations;
        # this is not a finite-difference approximation of system dynamics.
        value0 = hocbf_value_from_h_derivatives(h_derivatives(self.model, state, 0.0, safe_z3), self.gains)
        value1 = hocbf_value_from_h_derivatives(h_derivatives(self.model, state, 1.0, safe_z3), self.gains)
        slope = value1 - value0
        lo, hi = -float(self.config["physics"]["input_limit"]), float(self.config["physics"]["input_limit"])
        if self.slack_weight is not None:
            return self._plan_with_slack(value0, slope, lo, hi, nominal_input, started)
        if slope > 0:
            lo = max(lo, -value0 / slope)
        elif slope < 0:
            hi = min(hi, -value0 / slope)
        elif value0 < 0:
            return PlanResult(False, "HOCBF_HALFSPACE_INFEASIBLE", None, perf_counter() - started, value0)
        if lo > hi + 1e-12:
            return PlanResult(False, "HOCBF_INPUT_CONFLICT", None, perf_counter() - started, value0 + slope * np.clip(nominal_input, lo, hi))
        u = float(np.clip(nominal_input, lo, hi))
        # Store a degree-11 constant-input realization only as a callable carrier;
        # execution identifies this controller and uses control(0) zero-order held.
        coeff = np.zeros(12, dtype=float)
        coeff[6] = 0.0
        return PlanResult(True, "OPTIMAL_ANALYTIC_QP", coeff, perf_counter() - started, value0 + slope * u, constant_input=u)

    def _plan_with_slack(
        self, value0: float, slope: float, lo: float, hi: float, nominal_input: float, started: float) -> PlanResult:
        """Solve the scalar HOCBF-QP with an explicitly logged nonnegative slack.

        This is the exact minimizer of ``(u-u_nom)^2+w*delta^2`` with
        ``delta=max(0, -(psi_6(u)))``. It is equivalent to the two-variable
        convex QP but avoids creating a CVXPY problem at every 10 ms step.
        """
        weight = float(self.slack_weight)
        if weight <= 0.0:
            raise ValueError("slack_weight must be positive")
        candidates = [lo, hi, float(np.clip(nominal_input, lo, hi))]
        if abs(slope) > 1e-14:
            # Kink where slack changes between zero and positive.
            candidates.append(float(np.clip(-value0 / slope, lo, hi)))
            # Stationary point of the positive-slack quadratic branch.
            candidates.append(float(np.clip((nominal_input - weight * slope * value0) / (1.0 + weight * slope**2), lo, hi)))
        best: tuple[float, float, float] | None = None
        for u in candidates:
            residual = value0 + slope * u
            delta = max(0.0, -residual)
            objective = (u - nominal_input) ** 2 + weight * delta**2
            if best is None or objective < best[0]:
                best = (objective, u, delta)
        assert best is not None
        _, u, delta = best
        coeff = np.zeros(12, dtype=float)
        return PlanResult(
            True,
            "OPTIMAL_ANALYTIC_QP_SLACK",
            coeff,
            perf_counter() - started,
            value0 + slope * u,
            constant_input=u,
            slack=delta,
        )


def select_hocbf_gains(model: SpringMassModel, config: dict) -> tuple[list[float], np.ndarray]:
    """Apply the predeclared first-feasible gain rule; this is not a sensitivity study.

    A valid HOCBF initial condition needs both the nested values psi_0...psi_5
    and an actuator-bounded input satisfying psi_6>=0. Checking only the
    former is insufficient for this relative-degree-six QP.
    """
    initial = np.asarray(config["physics"]["initial_state"], dtype=float)
    safe_z3 = float(config["physics"]["safe_z3"])
    tol = float(config["hocbf"]["nested_tolerance"])
    limit = float(config["physics"]["input_limit"])
    for gain in config["hocbf"]["gain_candidates"]:
        gains = [float(gain)] * 6
        hds = h_derivatives(model, initial, 0.0, safe_z3)
        nested = nested_hocbf_values(hds, gains)
        endpoint_values = [
            hocbf_value_from_h_derivatives(h_derivatives(model, initial, candidate_u, safe_z3), gains)
            for candidate_u in (-limit, limit)
        ]
        if np.min(nested) >= -tol and max(endpoint_values) >= -tol:
            return gains, nested
    raise RuntimeError("No predeclared HOCBF gain satisfies initial nested feasibility")

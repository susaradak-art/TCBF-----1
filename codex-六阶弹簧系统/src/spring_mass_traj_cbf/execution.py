"""滚动控制与真实 ODE 执行日志。

新增代码明确区分“优化时的预测”与“执行后的状态”：所有结果均由此处的 RK4
实际状态生成，绝不直接把多项式预测曲线当作实验曲线。
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy as np

from .barriers import h_derivatives, hocbf_value_from_h_derivatives, nested_hocbf_values, trajectory_barrier
from .dynamics import SpringMassModel, rk4_step
from .nominal import nominal_control
from .planners import PlanResult
from .trajectory import output_and_input


class Planner(Protocol):
    def plan(self, state: np.ndarray, nominal_input: float) -> PlanResult: ...


@dataclass
class ExecutionLog:
    method: str
    time: np.ndarray
    state: np.ndarray
    control: np.ndarray
    h: np.ndarray
    traj_residual: np.ndarray
    hocbf_residual: np.ndarray
    nested_min: np.ndarray
    slack: np.ndarray
    planner_seconds: np.ndarray
    planner_status: list[str]
    success: bool
    failure_reason: str | None


def run_closed_loop(
    method: str,
    planner: Planner,
    model: SpringMassModel,
    config: dict,
    hocbf_gains: list[float],
) -> ExecutionLog:
    """Execute a controller in the same continuous ODE/RK4 loop for every method."""
    sim, physics = config["simulation"], config["physics"]
    control_period = float(sim["control_period"])
    ode_step = float(sim["ode_step"])
    end_time = float(sim["end_time"])
    substeps = int(round(control_period / ode_step))
    if abs(substeps * ode_step - control_period) > 1e-12:
        raise ValueError("control_period must be an integer multiple of ode_step")
    x = np.asarray(physics["initial_state"], dtype=float).copy()
    t = 0.0
    series = {key: [] for key in ("time", "state", "control", "h", "traj", "hocbf", "nested", "slack", "plan_seconds")}
    statuses: list[str] = []
    failed: str | None = None
    safe_z3 = float(physics["safe_z3"])
    input_limit = float(physics["input_limit"])
    pole = float(config["nominal_controller"]["pole"])
    desired_z3 = float(physics.get("desired_z3", safe_z3))
    gamma = float(config["trajectory"]["gamma"])

    for _ in range(int(round(end_time / control_period))):
        u_nom = nominal_control(model, x, desired_z3, pole, input_limit)
        plan = planner.plan(x, u_nom)
        statuses.append(plan.status)
        series["plan_seconds"].append(plan.elapsed_seconds)
        if not plan.success:
            failed = plan.status
            break
        if plan.constant_input is not None:
            control_at = lambda _local, u=float(plan.constant_input): u
        else:
            # Trajectory methods execute the time-varying input just planned.
            control_at = lambda local, p=plan: p.control(local)

        for local_index in range(substeps):
            local_time = local_index * ode_step
            u = float(control_at(local_time))
            # Log before the RK4 update. The same u is used for reported
            # feasibility values and the first RK4 stage.
            hds = h_derivatives(model, x, u, safe_z3)
            yds = model.output_derivatives(x, count=6)
            series["time"].append(t)
            series["state"].append(x.copy())
            series["control"].append(u)
            series["h"].append(hds[0])
            series["traj"].append(float(trajectory_barrier(yds, gamma, safe_z3)))
            series["hocbf"].append(float(hocbf_value_from_h_derivatives(hds, hocbf_gains)))
            series["nested"].append(float(np.min(nested_hocbf_values(hds, hocbf_gains))))
            series["slack"].append(float(plan.slack))
            x = rk4_step(model, x, t, ode_step, lambda absolute, start=t, fn=control_at: fn(absolute - start))
            t += ode_step

    # Add terminal state after a successful run so the full actual interval is present.
    if failed is None:
        final_u = float(series["control"][-1]) if series["control"] else 0.0
        hds = h_derivatives(model, x, final_u, safe_z3)
        yds = model.output_derivatives(x, count=6)
        series["time"].append(t)
        series["state"].append(x.copy())
        series["control"].append(final_u)
        series["h"].append(hds[0])
        series["traj"].append(float(trajectory_barrier(yds, gamma, safe_z3)))
        series["hocbf"].append(float(hocbf_value_from_h_derivatives(hds, hocbf_gains)))
        series["nested"].append(float(np.min(nested_hocbf_values(hds, hocbf_gains))))
        series["slack"].append(float(series["slack"][-1]) if series["slack"] else 0.0)

    return ExecutionLog(
        method=method,
        time=np.asarray(series["time"], dtype=float),
        state=np.asarray(series["state"], dtype=float).reshape((-1, 6)),
        control=np.asarray(series["control"], dtype=float),
        h=np.asarray(series["h"], dtype=float),
        traj_residual=np.asarray(series["traj"], dtype=float),
        hocbf_residual=np.asarray(series["hocbf"], dtype=float),
        nested_min=np.asarray(series["nested"], dtype=float),
        slack=np.asarray(series["slack"], dtype=float),
        planner_seconds=np.asarray(series["plan_seconds"], dtype=float),
        planner_status=statuses,
        success=failed is None,
        failure_reason=failed,
    )

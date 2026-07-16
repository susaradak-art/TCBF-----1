"""从真实 ODE 日志计算安全性、完整停止时间与求解统计。"""

from __future__ import annotations

import numpy as np

from .dynamics import SpringMassModel
from .execution import ExecutionLog


def stopping_components(log: ExecutionLog, model: SpringMassModel, config: dict) -> dict[str, np.ndarray]:
    """Return each time-series used by the full physical stopping definition."""
    # 新增：内部目标实验以 desired_z3 衡量停止；旧边界实验回退到 safe_z3。
    z_target = float(config["physics"].get("desired_z3", config["physics"]["safe_z3"]))
    target_h = float(config["physics"]["safe_z3"]) - z_target
    accelerations = np.vstack([model.acceleration(x, u) for x, u in zip(log.state, log.control)])
    return {
        "h": log.h,
        "position_error": np.max(np.abs(log.state[:, :3] - z_target), axis=1),
        "barrier_target_error": np.abs(log.h - target_h),
        "velocity_error": np.max(np.abs(log.state[:, 3:]), axis=1),
        "acceleration_error": np.max(np.abs(accelerations), axis=1),
        "input_error": np.abs(log.control),
    }


def stopping_time(log: ExecutionLog, model: SpringMassModel, config: dict) -> float | None:
    """Find earliest time whose following hold interval satisfies every stop inequality."""
    if not log.success or log.time.size == 0:
        return None
    comp = stopping_components(log, model, config)
    thresholds = config["stopping"]
    in_stop = (
        (comp["h"] >= -1e-9)
        & (comp["barrier_target_error"] <= float(thresholds["h"]))
        & (comp["position_error"] <= float(thresholds["position"]))
        & (comp["velocity_error"] <= float(thresholds["velocity"]))
        & (comp["acceleration_error"] <= float(thresholds["acceleration"]))
        & (comp["input_error"] <= float(thresholds["input"]))
    )
    samples = int(round(float(thresholds["hold_time"]) / float(config["simulation"]["ode_step"])))
    for idx in range(0, max(0, in_stop.size - samples)):
        if bool(np.all(in_stop[idx : idx + samples + 1])):
            return float(log.time[idx])
    return None


def summarize(log: ExecutionLog, model: SpringMassModel, config: dict) -> dict:
    """Produce JSON-safe metrics without hiding solver or safety failures."""
    if log.time.size == 0:
        return {"method": log.method, "success": False, "failure_reason": log.failure_reason}
    solve = log.planner_seconds
    return {
        "method": log.method,
        "success": log.success,
        "failure_reason": log.failure_reason,
        "min_h": float(np.min(log.h)),
        "first_violation_time": (float(log.time[np.where(log.h < 0.0)[0][0]]) if np.any(log.h < 0.0) else None),
        "min_traj_cbf_residual": float(np.min(log.traj_residual)),
        "min_hocbf_residual": float(np.min(log.hocbf_residual)),
        "min_nested_hocbf": float(np.min(log.nested_min)),
        "max_abs_input": float(np.max(np.abs(log.control))),
        "max_slack": float(np.max(log.slack)) if log.slack.size else 0.0,
        "slack_active_ratio": float(np.mean(log.slack > 1e-12)) if log.slack.size else 0.0,
        "stop_time": stopping_time(log, model, config),
        "solve_count": int(solve.size),
        "solve_success_rate": (float(sum(status.startswith("optimal") or status.startswith("OPTIMAL") for status in log.planner_status) / len(log.planner_status)) if log.planner_status else 0.0),
        "solve_seconds_median": (float(np.median(solve)) if solve.size else None),
        "solve_seconds_p95": (float(np.percentile(solve, 95)) if solve.size else None),
        "solve_seconds_max": (float(np.max(solve)) if solve.size else None),
    }

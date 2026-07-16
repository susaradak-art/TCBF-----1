"""TTCBF 论文内部目标场景的专用出图。

新增文件只画 Traj-CBF 与最终选中的一个 HOCBF 版本；硬 HOCBF
不可行时的短前缀只保存为诊断，绝不混入正式图。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .dynamics import SpringMassModel
from .execution import ExecutionLog
from .metrics import stopping_components, stopping_time


COLORS = {"traj_cbf": "#008B8B", "hocbf_qp": "#652884", "hocbf_qp_slack": "#E76253"}
LABELS = {"traj_cbf": "Traj-CBF", "hocbf_qp": "HOCBF-QP", "hocbf_qp_slack": "HOCBF-QP-SLACK"}


def _style() -> None:
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "ieee", "no-latex"])
    except (ImportError, OSError):
        pass
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "legend.fontsize": 9, "font.family": "serif"})


def _save(fig: plt.Figure, directory: Path, stem: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def _line(log: ExecutionLog) -> tuple[str, str]:
    return COLORS[log.method], "-" if log.method == "traj_cbf" else "--"


def plot_safety(logs: list[ExecutionLog], model: SpringMassModel, config: dict, directory: Path) -> None:
    """Plot true safety h and its nonzero target value in the paper scenario."""
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    safe = float(config["physics"]["safe_z3"])
    desired = float(config["physics"]["desired_z3"])
    h_target = safe - desired
    lower = min(float(np.min(log.h)) for log in logs) - 0.03
    for log in logs:
        color, style = _line(log)
        ax.plot(log.time, log.h, color=color, ls=style, lw=2.0, label=LABELS[log.method])
    ax.axhline(0.0, color="red", lw=1.0, ls="--", label=r"$h=0$")
    ax.axhline(h_target, color="black", lw=1.0, ls=":", label=rf"$h_{{\rm target}}={h_target:g}$")
    ax.fill_between([0.0, float(config["simulation"]["end_time"])], lower, 0.0, color="tab:red", alpha=0.15, label="unsafe")
    ax.set(xlabel=r"Time $t$ [s]", ylabel=r"Safety function $h(t)=1.5-z_3(t)$ [m]", xlim=(0, float(config["simulation"]["end_time"])))
    ax.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.tick_params(axis="both", direction="in")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.27), frameon=True)
    _save(fig, directory, "safety_h")


def plot_target_error(logs: list[ExecutionLog], model: SpringMassModel, config: dict, directory: Path) -> None:
    """Plot z3 target error and actual full-stop times, separate from safety h."""
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    desired = float(config["physics"]["desired_z3"])
    for log in logs:
        color, style = _line(log)
        error = np.abs(log.state[:, 2] - desired)
        ax.plot(log.time, error, color=color, ls=style, lw=2.0, label=LABELS[log.method])
        stop = stopping_time(log, model, config)
        if stop is not None:
            ax.axvline(stop, color=color, lw=1.0, ls=":")
    ax.axhline(float(config["stopping"]["position"]), color="black", lw=0.9, ls=":", label="position threshold")
    ax.set(xlabel=r"Time $t$ [s]", ylabel=r"$|z_3-z_{3,\rm des}|$ [m]", xlim=(0, float(config["simulation"]["end_time"])))
    ax.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.tick_params(axis="both", direction="in")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.27), frameon=True)
    _save(fig, directory, "target_error")


def plot_control(logs: list[ExecutionLog], config: dict, directory: Path) -> None:
    """Plot only the selected pair of actual executed controls."""
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for log in logs:
        color, style = _line(log)
        ax.plot(log.time, log.control, color=color, ls=style, lw=1.8, label=LABELS[log.method])
    limit = float(config["physics"]["input_limit"])
    ax.axhline(limit, color="red", lw=0.9, ls="--")
    ax.axhline(-limit, color="red", lw=0.9, ls="--", label=r"$u_{\min/\max}$")
    ax.set(xlabel=r"Time $t$ [s]", ylabel=r"Control $u$ [N]", xlim=(0, float(config["simulation"]["end_time"])))
    ax.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.tick_params(axis="both", direction="in")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.27), frameon=True)
    _save(fig, directory, "control_input")


def plot_stop_conditions(logs: list[ExecutionLog], model: SpringMassModel, config: dict, directory: Path) -> None:
    """Verify all masses settle at the internal target, not merely that h stays safe."""
    _style()
    names = [("position_error", r"$\max_i|z_i-z_{\rm des}|$", "position"), ("velocity_error", r"$\max_i|\dot z_i|$", "velocity"), ("acceleration_error", r"$\max_i|\ddot z_i|$", "acceleration"), ("input_error", r"$|u|$", "input")]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8), sharex=True)
    for ax, (key, ylabel, threshold) in zip(axes.ravel(), names):
        for log in logs:
            color, style = _line(log)
            ax.plot(log.time, stopping_components(log, model, config)[key], color=color, ls=style, lw=1.6, label=LABELS[log.method])
        ax.axhline(float(config["stopping"][threshold]), color="black", lw=0.8, ls=":")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.45)
        ax.tick_params(axis="both", direction="in")
    for ax in axes[-1]:
        ax.set_xlabel(r"Time $t$ [s]")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, directory, "stop_conditions")


def plot_slack(log: ExecutionLog, config: dict, directory: Path) -> None:
    """Generate this figure only when the selected HOCBF actually uses slack."""
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(log.time, log.slack, color=COLORS[log.method], lw=1.8, label=LABELS[log.method])
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.set(xlabel=r"Time $t$ [s]", ylabel=r"HOCBF slack $\delta$", xlim=(0, float(config["simulation"]["end_time"])))
    ax.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.tick_params(axis="both", direction="in")
    ax.legend(loc="upper right")
    _save(fig, directory, "hocbf_slack")

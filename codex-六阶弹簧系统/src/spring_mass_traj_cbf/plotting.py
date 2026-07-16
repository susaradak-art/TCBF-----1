"""面向论文的最小出图：主 h(t) 图、停止验证图和输入图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .dynamics import SpringMassModel
from .execution import ExecutionLog
from .metrics import stopping_components, stopping_time


COLORS = {"traj_cbf_horizon": "#008B8B", "hocbf_horizon": "#E76253", "hocbf_qp": "#652884"}
LABELS = {"traj_cbf_horizon": "Traj-CBF", "hocbf_horizon": "HOCBF (horizon)", "hocbf_qp": "HOCBF-QP"}


def _style() -> None:
    # SciencePlots was installed for this numerical-experiment project. It is
    # optional at runtime so missing LaTeX never changes simulation results.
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


def plot_h_convergence(logs: list[ExecutionLog], model: SpringMassModel, config: dict, directory: Path) -> None:
    """The unique main result: actual h(t), forbidden region, convergence band and T_stop."""
    _style()
    fig, ax = plt.subplots(figsize=(5, 3.8))
    lower = min(float(np.min(log.h)) for log in logs if log.time.size) - 0.02
    for log in logs:
        if not log.time.size:
            continue
        style = "-" if log.method == "traj_cbf_horizon" else "--"
        ax.plot(log.time, log.h, color=COLORS[log.method], lw=2.0, ls=style, label=LABELS[log.method])
        stop = stopping_time(log, model, config)
        if stop is not None:
            ax.axvline(stop, color=COLORS[log.method], lw=1.1, ls=":")
        elif not log.success:
            # 新增：失败方法的曲线只有很短的实际 ODE 前缀；用终止叉号明确
            # 标识“未完成”，避免视觉上像是被 Traj-CBF 曲线遮住或被省略。
            ax.scatter(log.time[-1], log.h[-1], color=COLORS[log.method], marker="x", s=30, zorder=5)
            ax.annotate(
                "stopped",
                xy=(log.time[-1], log.h[-1]),
                xytext=(4, 4),
                textcoords="offset points",
                color=COLORS[log.method],
                fontsize=7,
            )
    ax.axhline(0.0, color="red", lw=1.0, ls="--", label=r"$h=0$")
    ax.fill_between([0.0, float(config["simulation"]["end_time"])], lower, 0.0, color="tab:red", alpha=0.16, label="unsafe")
    ax.axhspan(0.0, float(config["stopping"]["h"]), color="tab:blue", alpha=0.10, label="convergence band")
    ax.set(xlabel=r"Time $t$ [s]", ylabel=r"Barrier function $h(x(t))$ [m]", xlim=(0, float(config["simulation"]["end_time"])))
    ax.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.tick_params(axis="both", direction="in")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=True)
    _save(fig, directory, "h_convergence")


def plot_stop_conditions(logs: list[ExecutionLog], model: SpringMassModel, config: dict, directory: Path) -> None:
    """Auxiliary evidence that h near zero means all masses truly stop, not only z3 arrives."""
    _style()
    names = [("position_error", r"$\max_i|z_i-z_b|$", "position"), ("velocity_error", r"$\max_i|\dot z_i|$", "velocity"), ("acceleration_error", r"$\max_i|\ddot z_i|$", "acceleration"), ("input_error", r"$|u|$", "input")]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8), sharex=True)
    for ax, (key, ylabel, threshold_key) in zip(axes.ravel(), names):
        for log in logs:
            if log.time.size:
                component = stopping_components(log, model, config)[key]
                ax.plot(log.time, component, color=COLORS[log.method], lw=1.6, ls=("-" if log.method == "traj_cbf_horizon" else "--"), label=LABELS[log.method])
        ax.axhline(float(config["stopping"][threshold_key]), color="k", lw=0.8, ls=":")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.45)
        ax.tick_params(axis="both", direction="in")
    for ax in axes[-1]:
        ax.set_xlabel(r"Time $t$ [s]")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, directory, "stop_conditions")


def plot_control(logs: list[ExecutionLog], config: dict, directory: Path) -> None:
    """Optional input diagnostic, common bounds and actual executed inputs only."""
    _style()
    fig, ax = plt.subplots(figsize=(5, 2.7))
    for log in logs:
        if log.time.size:
            ax.plot(log.time, log.control, color=COLORS[log.method], lw=1.7, ls=("-" if log.method == "traj_cbf_horizon" else "--"), label=LABELS[log.method])
    limit = float(config["physics"]["input_limit"])
    ax.axhline(limit, color="red", lw=0.9, ls="--")
    ax.axhline(-limit, color="red", lw=0.9, ls="--", label=r"$u_{min/max}$")
    ax.set(xlabel=r"Time $t$ [s]", ylabel=r"Control $u$ [N]", xlim=(0, float(config["simulation"]["end_time"])))
    ax.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.tick_params(axis="both", direction="in")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.27), frameon=True)
    _save(fig, directory, "control_input")

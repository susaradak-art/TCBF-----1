#!/usr/bin/env python3
"""Run the isolated TTCBF-paper internal-target comparison.

The formal figures contain Traj-CBF plus exactly one HOCBF baseline:
the first hard HOCBF-QP gain that completes the whole closed loop, or the
explicitly labelled slack fallback if no hard gain completes.  Failed hard-QP
prefixes are diagnostics only; they are never plotted as if they were a full
executed baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from spring_mass_traj_cbf.dynamics import SpringMassModel
from spring_mass_traj_cbf.execution import run_closed_loop
from spring_mass_traj_cbf.metrics import stopping_time, summarize
from spring_mass_traj_cbf.paper_plotting import (
    plot_control,
    plot_safety,
    plot_slack,
    plot_stop_conditions,
    plot_target_error,
)
from spring_mass_traj_cbf.planners import HorizonPolynomialPlanner, PointwiseHOCBFQP


def save_log(path: Path, log) -> None:
    """Persist only actual RK4 samples, so every figure can be reproduced."""
    np.savez_compressed(
        path,
        time=log.time,
        state=log.state,
        control=log.control,
        h=log.h,
        traj_residual=log.traj_residual,
        hocbf_residual=log.hocbf_residual,
        nested_min=log.nested_min,
        slack=log.slack,
        planner_seconds=log.planner_seconds,
        planner_status=np.asarray(log.planner_status, dtype=str),
    )


def hard_hocbf_complete(log, model: SpringMassModel, config: dict) -> bool:
    """A hard baseline is formal-figure eligible only when it really completes."""
    return bool(
        log.success
        and log.time.size > 0
        and float(np.min(log.h)) >= -1.0e-9
        and stopping_time(log, model, config) is not None
    )


def run_hard_gain_screen(model: SpringMassModel, config: dict) -> tuple[object | None, list[float] | None, list[dict]]:
    """Try the predeclared hard gains in order and retain diagnostics only."""
    diagnostics: list[dict] = []
    for gain in config["hocbf"]["hard_gain_candidates"]:
        gains = [float(gain)] * 6
        log = run_closed_loop("hocbf_qp", PointwiseHOCBFQP(model, config, gains), model, config, gains)
        report = summarize(log, model, config)
        complete = hard_hocbf_complete(log, model, config)
        diagnostics.append(
            {
                "gain": float(gain),
                "full_execution": bool(log.success),
                "formal_figure_eligible": complete,
                "summary": report,
            }
        )
        print(
            f"hard HOCBF gain={gain:g}: success={log.success}, "
            f"stop_time={report.get('stop_time')}, reason={log.failure_reason}",
            flush=True,
        )
        if complete:
            return log, gains, diagnostics
    return None, None, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    output = Path(args.output_dir).resolve()
    logs_dir, figures_dir = output / "logs", output / "figures"
    logs_dir.mkdir(parents=True, exist_ok=True)
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # The implementation fixes the TTCBF reference mass at 1 kg; only k is a
    # model constructor parameter.  Keep the YAML mass as a documented setup.
    if float(config["physics"]["mass"]) != 1.0:
        raise ValueError("SpringMassModel implements the paper's unit-mass system only")
    model = SpringMassModel(stiffness=float(config["physics"]["stiffness"]))
    # New scenario: execute the proposed trajectory controller against the same RK4 model.
    traj_gains = [float(config["hocbf"]["slack_gain"])] * 6
    print("Running Traj-CBF with real RK4 execution ...", flush=True)
    traj_log = run_closed_loop(
        "traj_cbf", HorizonPolynomialPlanner("traj_cbf", model, config), model, config, traj_gains
    )
    if not traj_log.success:
        raise RuntimeError(f"Traj-CBF did not complete: {traj_log.failure_reason}")
    save_log(logs_dir / "traj_cbf.npz", traj_log)

    print("Screening predeclared hard HOCBF-QP gains ...", flush=True)
    hard_log, hard_gains, hard_diagnostics = run_hard_gain_screen(model, config)
    if hard_log is not None and hard_gains is not None:
        chosen_log, chosen_gains, chosen_kind = hard_log, hard_gains, "hocbf_qp"
        # A hard method shown in a formal figure has a complete RK4 log.
        save_log(logs_dir / "hocbf_qp.npz", chosen_log)
    else:
        # The fallback is explicitly a different method: its nonzero slack is logged and plotted.
        chosen_gains = [float(config["hocbf"]["slack_gain"])] * 6
        print("No hard HOCBF-QP candidate completed; running explicit slack fallback ...", flush=True)
        chosen_log = run_closed_loop(
            "hocbf_qp_slack",
            PointwiseHOCBFQP(
                model, config, chosen_gains, slack_weight=float(config["hocbf"]["slack_weight"])
            ),
            model,
            config,
            chosen_gains,
        )
        if not chosen_log.success:
            raise RuntimeError(f"HOCBF-QP-SLACK did not complete: {chosen_log.failure_reason}")
        chosen_kind = "hocbf_qp_slack"
        save_log(logs_dir / "hocbf_qp_slack.npz", chosen_log)

    # No failed hard-prefix log is saved as a formal comparison curve.
    with (output / "hard_hocbf_diagnostic.json").open("w", encoding="utf-8") as file:
        json.dump(hard_diagnostics, file, indent=2, ensure_ascii=False)
    summary = {
        "scenario": "TTCBF-paper internal target (x3_des=3.0 m, x3_safe=3.5 m)",
        "config": str(config_path),
        "formal_methods": ["traj_cbf", chosen_kind],
        "chosen_hocbf_gains": chosen_gains,
        "hard_hocbf_screen": hard_diagnostics,
        "methods": [summarize(traj_log, model, config), summarize(chosen_log, model, config)],
    }
    with (output / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    formal_logs = [traj_log, chosen_log]
    plot_safety(formal_logs, model, config, figures_dir)
    plot_target_error(formal_logs, model, config, figures_dir)
    plot_control(formal_logs, config, figures_dir)
    plot_stop_conditions(formal_logs, model, config, figures_dir)
    if chosen_kind == "hocbf_qp_slack":
        plot_slack(chosen_log, config, figures_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

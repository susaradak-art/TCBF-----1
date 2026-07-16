#!/usr/bin/env python3
"""Run the fixed six-order boundary-goal comparison and save raw ODE data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from spring_mass_traj_cbf.dynamics import SpringMassModel
from spring_mass_traj_cbf.execution import run_closed_loop
from spring_mass_traj_cbf.metrics import summarize
from spring_mass_traj_cbf.planners import HorizonPolynomialPlanner, PointwiseHOCBFQP, select_hocbf_gains
from spring_mass_traj_cbf.plotting import plot_control, plot_h_convergence, plot_stop_conditions


def save_log(path: Path, log) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    output = Path(args.output_dir)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    model = SpringMassModel(stiffness=float(config["physics"]["stiffness"]))
    gains, initial_nested = select_hocbf_gains(model, config)
    print(f"Fixed HOCBF gains: {gains}; initial min nested psi={initial_nested.min():.6g}")

    # The first two planners share every construction except _safe_expression.
    planners = [
        ("traj_cbf_horizon", HorizonPolynomialPlanner("traj_cbf", model, config)),
        ("hocbf_horizon", HorizonPolynomialPlanner("hocbf", model, config, gains)),
        ("hocbf_qp", PointwiseHOCBFQP(model, config, gains)),
    ]
    logs = []
    for method, planner in planners:
        print(f"Running {method} ...", flush=True)
        log = run_closed_loop(method, planner, model, config, gains)
        logs.append(log)
        save_log(output / "logs" / f"{method}.npz", log)

    summary = {
        "hocbf_gains": gains,
        "initial_nested_hocbf": initial_nested.tolist(),
        "methods": [summarize(log, model, config) for log in logs],
    }
    with open(output / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    figures = output / "figures"
    plot_h_convergence(logs, model, config, figures)
    plot_stop_conditions(logs, model, config, figures)
    plot_control(logs, config, figures)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Regression checks for the isolated TTCBF-paper internal-target scenario."""

from pathlib import Path

import numpy as np
import yaml

from spring_mass_traj_cbf.dynamics import SpringMassModel
from spring_mass_traj_cbf.execution import ExecutionLog
from spring_mass_traj_cbf.metrics import stopping_components
from spring_mass_traj_cbf.planners import PointwiseHOCBFQP


def paper_config() -> dict:
    root = Path(__file__).parents[1]
    return yaml.safe_load((root / "configs/paper_internal_goal.yaml").read_text(encoding="utf-8"))


def test_internal_target_has_nonzero_safe_barrier_equilibrium():
    config = paper_config()
    assert config["physics"]["safe_z3"] - config["physics"]["desired_z3"] == 0.5


def test_stop_metric_targets_desired_point_not_safety_boundary():
    config = paper_config()
    state = np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    log = ExecutionLog(
        method="test",
        time=np.array([0.0]),
        state=state,
        control=np.array([0.0]),
        h=np.array([0.5]),
        traj_residual=np.array([0.0]),
        hocbf_residual=np.array([0.0]),
        nested_min=np.array([0.0]),
        slack=np.array([0.0]),
        planner_seconds=np.array([]),
        planner_status=[],
        success=True,
        failure_reason=None,
    )
    components = stopping_components(log, SpringMassModel(), config)
    assert components["position_error"][0] == 0.0
    assert components["barrier_target_error"][0] == 0.0


def test_slack_qp_preserves_input_bound_and_accounts_for_conflict():
    config = paper_config()
    planner = PointwiseHOCBFQP(SpringMassModel(), config, [1.0] * 6, slack_weight=100.0)
    # This synthetic scalar halfspace requires u <= -9.44 without slack, beyond -5.
    result = planner._plan_with_slack(value0=-236.0, slope=-25.0, lo=-5.0, hi=5.0, nominal_input=0.0, started=0.0)
    assert result.success
    assert -5.0 <= float(result.constant_input) <= 5.0
    assert result.slack > 0.0
    assert np.isclose(result.slack, -( -236.0 - 25.0 * float(result.constant_input) ))

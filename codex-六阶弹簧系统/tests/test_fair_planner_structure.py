"""Ensure the two main planners only exchange the safety expression."""

from pathlib import Path

import numpy as np
import yaml
from numpy.polynomial import Polynomial

from spring_mass_traj_cbf.dynamics import SpringMassModel
from spring_mass_traj_cbf.planners import HorizonPolynomialPlanner, select_hocbf_gains


def test_main_planners_share_time_grid_and_free_dimension():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "configs/main_boundary_goal.yaml").read_text(encoding="utf-8"))
    model = SpringMassModel()
    gains, _ = select_hocbf_gains(model, config)
    traj = HorizonPolynomialPlanner("traj_cbf", model, config)
    hocbf = HorizonPolynomialPlanner("hocbf", model, config, gains)
    assert traj.free.shape == hocbf.free.shape
    assert traj.times.tolist() == hocbf.times.tolist()
    assert len(traj.problem.constraints) == len(hocbf.problem.constraints)


def test_exact_extrema_include_an_input_peak_between_base_grid_nodes():
    """The continuous-time audit must not rely on the 51-point QP grid."""
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "configs/main_boundary_goal.yaml").read_text(encoding="utf-8"))
    planner = HorizonPolynomialPlanner("traj_cbf", SpringMassModel(), config)
    # The generic extrema routine sees a maximum at s=0.43, deliberately
    # between 51-point base-grid nodes.
    extrema = planner._unit_interval_extrema(Polynomial([0.0, 0.86, -1.0]))
    assert np.any(np.isclose(extrema, 0.43, atol=1e-10))

"""Tests that the Traj-CBF output polynomial is exactly realizable by the ODE."""

import numpy as np

from spring_mass_traj_cbf.dynamics import SpringMassModel
from spring_mass_traj_cbf.trajectory import output_and_input, realized_state_from_output_derivatives


def test_output_realization_map_satisfies_spring_mass_dynamics():
    rng = np.random.default_rng(7)
    coeff = rng.normal(scale=0.02, size=12)
    horizon = 1.7
    times = np.linspace(0.0, 0.8, 17)
    derivatives, inputs = output_and_input(coeff, times, horizon=horizon)
    model = SpringMassModel()
    for index, _ in enumerate(times):
        state = realized_state_from_output_derivatives(derivatives[:, index])
        state_dot_from_map = realized_state_from_output_derivatives(derivatives[1:7, index])
        np.testing.assert_allclose(model.derivative(state, inputs[index]), state_dot_from_map, rtol=1e-10, atol=1e-10)


def test_initial_six_derivatives_are_encoded_exactly():
    derivatives = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
    free = np.zeros(6)
    from spring_mass_traj_cbf.trajectory import PolynomialBasis
    basis = PolynomialBasis(11, horizon=1.7)
    coeff = basis.coefficients_from_initial_derivatives(derivatives, free)
    got, _ = output_and_input(coeff, np.array([0.0]), horizon=1.7)
    np.testing.assert_allclose(got[:6, 0], derivatives, atol=1e-12)

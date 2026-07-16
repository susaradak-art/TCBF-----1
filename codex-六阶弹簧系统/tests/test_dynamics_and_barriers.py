"""Regression tests for the physical model and six-order barrier derivation."""

import math
import numpy as np

from spring_mass_traj_cbf.barriers import h_derivatives, hocbf_value_from_h_derivatives
from spring_mass_traj_cbf.dynamics import SpringMassModel, rk4_step


def test_equilibrium_remains_at_rest_without_input():
    model = SpringMassModel()
    x = np.zeros(6)
    np.testing.assert_allclose(model.derivative(x, 0.0), 0.0)
    np.testing.assert_allclose(rk4_step(model, x, 0.0, 0.01, lambda _: 0.0), x)


def test_sixth_derivative_is_first_with_input_coefficient():
    model = SpringMassModel()
    x = np.array([0.2, -0.1, 0.3, 0.4, -0.2, 0.1])
    deriv_at_zero = h_derivatives(model, x, 0.0, 1.5)
    deriv_at_one = h_derivatives(model, x, 1.0, 1.5)
    np.testing.assert_allclose(deriv_at_one[:6], deriv_at_zero[:6], atol=1e-12)
    np.testing.assert_allclose(deriv_at_one[6] - deriv_at_zero[6], -25.0, atol=1e-12)


def test_equal_gain_hocbf_matches_binomial_expansion():
    hds = np.arange(7, dtype=float)
    gain = 0.4
    expected = sum(math.comb(6, i) * gain ** (6 - i) * hds[i] for i in range(7))
    actual = hocbf_value_from_h_derivatives(hds, [gain] * 6)
    np.testing.assert_allclose(actual, expected)

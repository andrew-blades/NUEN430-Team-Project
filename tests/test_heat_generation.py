import numpy as np
import pytest

from solvers.heat_generation import normalize_fission_heat


def test_group_major_flux_produces_normalized_fuel_heat():
    fuel = np.array([[True, False], [True, False]])
    flux = np.array([2, 100, 4, 100, 0, 100, 4, 100], dtype=float)
    scaled_flux, heat = normalize_fission_heat(
        flux, np.array([[1.0, 2.0]]), fuel, 30.0, 1.0
    )

    expected = np.array([[2, 0], [12, 0]]) * (30 / 7)
    np.testing.assert_allclose(heat, expected)
    np.testing.assert_allclose(scaled_flux, flux * (30 / 7))
    assert np.mean(heat[fuel]) == pytest.approx(30)
    assert np.sum(heat) * 0.5**2 == pytest.approx(30 * 2 * 0.5**2)


def test_zero_fission_heat_is_rejected():
    with pytest.raises(ValueError, match="finite positive average"):
        normalize_fission_heat(np.zeros(4), [[1.0]], np.ones((2, 2)), 30, 1)


def test_mesh_without_fuel_is_rejected():
    with pytest.raises(ValueError, match="contain fuel"):
        normalize_fission_heat(np.ones(4), [[1.0]], np.zeros((2, 2)), 30, 1)

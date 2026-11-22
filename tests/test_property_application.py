from pathlib import Path

import numpy as np
import pytest

from meshing.property_application import create_thermoprop_dense_matrices


def test_thermophysical_matrices_use_centimeter_units():
    path = Path(__file__).resolve().parents[1] / "src" / "materials" / "thermophysical.yaml"
    template = np.array([[0, 1], [1, 0]])
    density, specific_heat, conductivity = create_thermoprop_dense_matrices(
        template, ["density", "specific_heat", "thermal_conductivity"], path
    )

    np.testing.assert_allclose(density, [[0.0009965, 0.00655], [0.00655, 0.0009965]])
    np.testing.assert_allclose(specific_heat, [[4179, 2.15196e6], [2.15196e6, 4179]])
    np.testing.assert_allclose(conductivity, [[0.00613, 0.18], [0.18, 0.00613]])


def test_centimeter_units_are_not_converted_twice(tmp_path):
    path = tmp_path / "properties.yaml"
    path.write_text(
        "material:\n"
        "  density: {value: 0.005, units: kg/cm^3}\n"
        "  Cp: {value: 100, units: J/kg-C}\n"
        "  thermal_conductivity: {value: 0.2, units: W/cm-C}\n",
        encoding="utf-8",
    )

    density, conductivity = create_thermoprop_dense_matrices(
        np.array([[0]]), ["density", "thermal_conductivity"], path
    )

    np.testing.assert_allclose(density, [[0.005]])
    np.testing.assert_allclose(conductivity, [[0.2]])


def test_unsupported_units_raise_an_error(tmp_path):
    path = tmp_path / "properties.yaml"
    path.write_text(
        "material:\n"
        "  density: {value: 1, units: g/cm^3}\n"
        "  Cp: {value: 100, units: J/kg-C}\n"
        "  thermal_conductivity: {value: 1, units: W/m-C}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported units 'g/cm\\^3' for density in material"):
        create_thermoprop_dense_matrices(np.array([[0]]), ["density"], path)

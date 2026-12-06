from pathlib import Path

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from meshing.property_application import create_thermoprop_dense_matrices
from solvers.solver_setups import (
    create_column_major_cell_indices,
    harmonic_averager,
    harmonic_averages_to_sparse_entries,
)


def normalize_fission_heat(phi, fuel_fission_xs, fuel_mask, average_heat_w_cm3, energy_per_fission, h_cell):
    """Scale group-major flux to the fuel-average heat rate; return flux and W/cm^3."""
    fuel_mask = np.asarray(fuel_mask, dtype=bool).ravel()
    fission_xs = np.asarray(fuel_fission_xs)  # (cells, groups)
    num_cells, num_groups = fission_xs.shape

    flux_by_cell = np.asarray(phi).reshape(num_groups, num_cells).T
    heat_density = energy_per_fission * np.sum(
        fission_xs * flux_by_cell, axis=1
    )
    heat_density = np.where(fuel_mask, heat_density, 0.0)

    scale = average_heat_w_cm3 / np.mean(heat_density[fuel_mask])
    return np.asarray(phi) * scale, heat_density * scale


def solve_temperature_backward_euler(
    phi,
    fuel_fission_xs,
    fuel_mask,
    mat_id_array,
    temperature_previous,
    dt,
    h_cell,
    energy_per_fission=200e6 * 1.60218e-19,
    boundary_temperature=300.0,
):
    """Advance the existing 2D fuel temperature field by one backward-Euler step."""

    material_ids = np.asarray(mat_id_array)
    fuel_mask = np.asarray(fuel_mask, dtype=bool)
    temperature_previous = np.asarray(temperature_previous, dtype=float)
    fission_xs = np.asarray(fuel_fission_xs, dtype=float)
    phi = np.asarray(phi, dtype=float)
    num_cells, num_groups = fission_xs.shape


    flux_by_cell = phi.reshape(num_groups, num_cells).T
    heat_density = energy_per_fission * np.sum(
        fission_xs * flux_by_cell, axis=1
    )
    heat_density = np.where(fuel_mask.ravel(order="C"), heat_density, 0.0)

    property_path = Path(__file__).resolve().parents[1] / "materials" / "thermophysical.yaml"
    density, specific_heat, conductivity = create_thermoprop_dense_matrices(
        material_ids,
        ["density", "specific_heat", "thermal_conductivity"],
        property_path,
    )
    k_x_faces, k_y_faces = harmonic_averager(conductivity)
    a_central, a_west, a_east, a_north, a_south = harmonic_averages_to_sparse_entries(
        k_x_faces,
        k_y_faces,
    )

    k_grid, inner_k, west_k, east_k, north_k, south_k = (
        create_column_major_cell_indices(material_ids)
    )
    top_boundary = k_grid[0, :].ravel(order="C")
    bottom_boundary = k_grid[-1, :].ravel(order="C")
    left_boundary = k_grid[1:-1, 0].ravel(order="C")
    right_boundary = k_grid[1:-1, -1].ravel(order="C")
    all_boundary_k = np.unique(
        np.hstack([top_boundary, bottom_boundary, left_boundary, right_boundary])
    )
    water_k = np.flatnonzero(material_ids.ravel(order="C") == 0)
    fixed_k = np.unique(np.hstack([all_boundary_k, water_k]))
    fuel_inner_mask = material_ids.ravel(order="C")[inner_k] == 1
    fuel_inner_k = inner_k[fuel_inner_mask]

    capacity = density * specific_heat * h_cell**2
    capacity_rate = capacity.ravel(order="C") / dt
    central = a_central[fuel_inner_mask] + capacity_rate[fuel_inner_k]

    rows = np.hstack([
        fuel_inner_k,
        fuel_inner_k,
        fuel_inner_k,
        fuel_inner_k,
        fuel_inner_k,
        fixed_k,
    ])
    cols = np.hstack([
        fuel_inner_k,
        west_k[fuel_inner_mask],
        east_k[fuel_inner_mask],
        north_k[fuel_inner_mask],
        south_k[fuel_inner_mask],
        fixed_k,
    ])
    vals = np.hstack([
        central,
        -a_west[fuel_inner_mask],
        -a_east[fuel_inner_mask],
        -a_north[fuel_inner_mask],
        -a_south[fuel_inner_mask],
        np.ones_like(fixed_k, dtype=float),
    ])

    num_cells = material_ids.size
    temperature_operator = sps.csr_matrix(
        (vals, (rows, cols)),
        shape=(num_cells, num_cells),
    )
    rhs = np.zeros(num_cells)
    previous = temperature_previous.ravel(order="C")
    generation = heat_density * h_cell**2
    rhs[fuel_inner_k] = (
        capacity_rate[fuel_inner_k] * previous[fuel_inner_k]
        + generation[fuel_inner_k]
    )
    rhs[fixed_k] = boundary_temperature

    return spla.spsolve(
        temperature_operator,
        rhs,
    ).reshape(material_ids.shape)


def get_isotherm(temp_map:np.ndarray, tol = 1e-1):
    temp_map = np.round(temp_map/tol)*tol #bucketing values that are the same within tolerance
    isotemps = np.unique(temp_map)
    isotherm_ind = [np.where(temp_map == isotemp) for isotemp in isotemps]
    #isotherm_ind[i] corresponds to array of indices at temperature = isotemps[i]
    return isotemps, isotherm_ind, temp_map

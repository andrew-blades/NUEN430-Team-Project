"""Manually benchmark MGXS temperature binning against the unbinned solve.

This was written with AI. It borrowed our existing solver setup and code we wrote to compare the effect of binning sizes. 

Run from the repository root with:
    python tests/benchmark_temperature_binning.py

This file is intentionally named without a ``test_`` prefix so pytest does not
collect it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meshing.mesh_builder import build_single_rod_mesh
from meshing.property_application import create_thermoprop_dense_matrices
from solvers.diffusion_setups import (
    build_F_array,
    build_LHS_array,
    perform_scaled_power_iteration,
)
from solvers.heat_generation import normalize_fission_heat
from solvers.interpolator import MGXSInterpolator
from solvers.solver_setups import (
    create_column_major_cell_indices,
    harmonic_averager,
    harmonic_averages_to_sparse_entries,
)


VOL_HEAT_RATE = 30.0
N = 100
BORON_PPM = 17250
T_BOUNDARY = 300.0
MAX_PICARD_ITERS = 50
TEMPERATURE_TOL = 1.0
K_TOL = 1e-5
RELAXATION = 0.7
ENERGY_PER_FISSION = 200e6 * 1.60218e-19
REPEAT_COUNT = 3
BASE_SEED = 430
BIN_SIZES = (0.0, 0.1, 0.4, 0.8)
TEMPERATURE_ENTRIES = [
    294,
    300,
    324,
    350,
    374,
    400,
    424,
    450,
    474,
    500,
    524,
    550,
    574,
    600,
    624,
    650,
    800,
    1000,
    1200,
]
PPM_ENTRIES = [17000, 17500, 18000]
THERMOPHYSICAL_PROPERTIES = SRC_ROOT / "materials" / "thermophysical.yaml"


@dataclass
class Problem:
    mat_id_array: np.ndarray
    h_cell: float
    rod_mask: np.ndarray
    rod_mask_flattened: np.ndarray
    rod_inner_k: np.ndarray
    fixed_k: np.ndarray
    num_cells: int
    temperature_solver: spla.SuperLU


@dataclass
class SolveResult:
    bin_size: float
    seed: int
    temperature: np.ndarray
    heat_density: np.ndarray
    k_eff: float
    linear_power: float
    picard_iterations: int
    converged: bool
    final_temperature_change: float
    interpolation_times: list[float]
    picard_iteration_times: list[float]
    full_solve_time: float


@dataclass
class Comparison:
    max_temperature_difference: float
    mean_fuel_temperature: float
    mean_fuel_temperature_difference: float
    k_eff: float
    k_eff_difference: float
    max_heat_difference: float
    rms_heat_difference: float
    linear_power: float
    linear_power_difference: float


def build_problem() -> Problem:
    mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=False)
    rod_mask = mat_id_array == 1
    rod_mask_flattened = rod_mask.ravel(order="C")

    thermo_props = create_thermoprop_dense_matrices(
        mat_id_array,
        ["density", "specific_heat", "thermal_conductivity"],
        THERMOPHYSICAL_PROPERTIES,
    )
    conductivity = thermo_props[2]
    k_x_faces, k_y_faces = harmonic_averager(conductivity)
    k_grid, inner_k, west_k, east_k, north_k, south_k = (
        create_column_major_cell_indices(mat_id_array)
    )
    a_central, a_west, a_east, a_north, a_south = (
        harmonic_averages_to_sparse_entries(k_x_faces, k_y_faces)
    )

    top_boundary = k_grid[0, :].ravel(order="C")
    bottom_boundary = k_grid[-1, :].ravel(order="C")
    left_boundary = k_grid[1:-1, 0].ravel(order="C")
    right_boundary = k_grid[1:-1, -1].ravel(order="C")
    all_boundary_k = np.unique(
        np.hstack([top_boundary, bottom_boundary, left_boundary, right_boundary])
    )
    water_k = np.flatnonzero(mat_id_array.ravel(order="C") == 0)
    fixed_k = np.unique(np.hstack([all_boundary_k, water_k]))

    rod_inner_mask = mat_id_array.ravel(order="C")[inner_k] == 1
    rod_inner_k = inner_k[rod_inner_mask]
    rows = np.hstack(
        [rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k, fixed_k]
    )
    cols = np.hstack(
        [
            rod_inner_k,
            west_k[rod_inner_mask],
            east_k[rod_inner_mask],
            north_k[rod_inner_mask],
            south_k[rod_inner_mask],
            fixed_k,
        ]
    )
    vals = np.hstack(
        [
            a_central[rod_inner_mask],
            -a_west[rod_inner_mask],
            -a_east[rod_inner_mask],
            -a_north[rod_inner_mask],
            -a_south[rod_inner_mask],
            np.ones_like(fixed_k, dtype=np.float64),
        ]
    )

    num_cells = mat_id_array.size
    temperature_matrix = sps.csr_matrix(
        (vals, (rows, cols)),
        shape=(num_cells, num_cells),
    )
    return Problem(
        mat_id_array=mat_id_array,
        h_cell=h_cell,
        rod_mask=rod_mask,
        rod_mask_flattened=rod_mask_flattened,
        rod_inner_k=rod_inner_k,
        fixed_k=fixed_k,
        num_cells=num_cells,
        temperature_solver=spla.splu(temperature_matrix.tocsc()),
    )


def run_full_solve(bin_size: float, seed: int) -> SolveResult:
    full_solve_start = perf_counter()
    np.random.seed(seed)

    problem = build_problem()
    mgxs_interpolator = MGXSInterpolator(TEMPERATURE_ENTRIES, PPM_ENTRIES)
    temperature_2d = np.full(problem.mat_id_array.shape, T_BOUNDARY)
    mgxs_index_array = np.arange(problem.num_cells).reshape(problem.mat_id_array.shape)
    interpolation_times = []
    picard_iteration_times = []
    k_old = None
    converged = False
    heat_density = np.zeros(problem.num_cells)
    k_eff = 0.0
    linear_power = 0.0
    temperature_change = np.inf

    for picard_iteration in range(MAX_PICARD_ITERS):
        picard_iteration_start = perf_counter()
        temperature_1d = temperature_2d.ravel(order="C")

        interpolation_start = perf_counter()
        mgxs_list = mgxs_interpolator.update_xs_by_temperature(
            temperature_1d,
            BORON_PPM,
            problem.rod_mask_flattened,
            water_temperature=T_BOUNDARY,
            binning_tolerance=bin_size,
        )
        interpolation_times.append(perf_counter() - interpolation_start)

        num_groups = len(mgxs_list[0][1])
        fission_xs = np.array(
            [
                cell_xs[4]
                if len(cell_xs) > 4
                else np.zeros(num_groups)
                for cell_xs in mgxs_list
            ]
        )
        lhs = sps.block_array(
            build_LHS_array(
                mgxs_list,
                num_groups,
                mgxs_index_array,
                N,
                problem.h_cell,
            ),
            format="csr",
        )
        rhs = build_F_array(mgxs_list, num_groups, mgxs_index_array, N, problem.h_cell)
        k_eff, phi, _ = perform_scaled_power_iteration(
            lhs,
            rhs,
            num_groups,
            N,
            max_iters=1000,
            k_0=1.0,
            tol=1e-6,
        )

        _, heat_density = normalize_fission_heat(
            phi,
            fission_xs,
            problem.rod_mask,
            VOL_HEAT_RATE,
            ENERGY_PER_FISSION,
            problem.h_cell,
        )
        linear_power = np.sum(heat_density) * problem.h_cell**2

        temperature_rhs = np.zeros(problem.num_cells)
        generation = heat_density.ravel(order="C") * problem.h_cell**2
        temperature_rhs[problem.rod_inner_k] = generation[problem.rod_inner_k]
        temperature_rhs[problem.fixed_k] = T_BOUNDARY
        new_temperature = problem.temperature_solver.solve(temperature_rhs).reshape(
            problem.mat_id_array.shape
        )

        temperature_change = np.max(np.abs(new_temperature - temperature_2d))
        temperature_2d += RELAXATION * (new_temperature - temperature_2d)
        k_change = np.inf if k_old is None else abs(k_eff - k_old)
        k_old = k_eff
        picard_iteration_times.append(perf_counter() - picard_iteration_start)

        if temperature_change < TEMPERATURE_TOL and k_change < K_TOL:
            converged = True
            break

    full_solve_time = perf_counter() - full_solve_start
    return SolveResult(
        bin_size=bin_size,
        seed=seed,
        temperature=temperature_2d,
        heat_density=heat_density.reshape(problem.mat_id_array.shape),
        k_eff=k_eff,
        linear_power=linear_power,
        picard_iterations=len(picard_iteration_times),
        converged=converged,
        final_temperature_change=temperature_change,
        interpolation_times=interpolation_times,
        picard_iteration_times=picard_iteration_times,
        full_solve_time=full_solve_time,
    )


def compare_result(
    candidate: SolveResult,
    reference: SolveResult,
    rod_mask: np.ndarray,
) -> Comparison:
    temperature_difference = candidate.temperature - reference.temperature
    heat_difference = candidate.heat_density - reference.heat_density
    candidate_mean_temperature = np.mean(candidate.temperature[rod_mask])
    reference_mean_temperature = np.mean(reference.temperature[rod_mask])

    return Comparison(
        max_temperature_difference=np.max(np.abs(temperature_difference)),
        mean_fuel_temperature=candidate_mean_temperature,
        mean_fuel_temperature_difference=(
            candidate_mean_temperature - reference_mean_temperature
        ),
        k_eff=candidate.k_eff,
        k_eff_difference=candidate.k_eff - reference.k_eff,
        max_heat_difference=np.max(np.abs(heat_difference)),
        rms_heat_difference=np.sqrt(np.mean(heat_difference**2)),
        linear_power=candidate.linear_power,
        linear_power_difference=candidate.linear_power - reference.linear_power,
    )


def print_detailed_results(
    repetition: int,
    results: dict[float, SolveResult],
    rod_mask: np.ndarray,
) -> None:
    print(f"\nRepetition {repetition + 1}")
    print(
        " bin(K)  max|dT|(K)  mean fuel(K)  dmean(K)      d(k_eff) "
        " max|dq|    RMS dq  linear power  dlinear power  avg interp  avg Picard"
    )
    reference = results[BIN_SIZES[0]]
    for bin_size in BIN_SIZES:
        result = results[bin_size]
        comparison = compare_result(result, reference, rod_mask)
        print(
            f"{bin_size:>7.1f}"
            f"{comparison.max_temperature_difference:>13.3e}"
            f"{comparison.mean_fuel_temperature:>14.6f}"
            f"{comparison.mean_fuel_temperature_difference:>11.3e}"
            f"{comparison.k_eff_difference:>15.3e}"
            f"{comparison.max_heat_difference:>10.3e}"
            f"{comparison.rms_heat_difference:>10.3e}"
            f"{comparison.linear_power:>14.6f}"
            f"{comparison.linear_power_difference:>16.3e}"
            f"{np.mean(result.interpolation_times):>13.6f}"
            f"{np.mean(result.picard_iteration_times):>12.6f}"
        )


def print_summary(
    results_by_bin: dict[float, list[SolveResult]],
    rod_mask: np.ndarray,
) -> None:
    references = results_by_bin[BIN_SIZES[0]]
    print("\n" + "=" * 100)
    print("TEMPERATURE BINNING BENCHMARK SUMMARY")
    print("=" * 100)
    print(
        " bin   max|dT|    mean fuel T    dmean T       k_eff       dk_eff"
        "    max|dq|     RMS dq   linear power  dlinear power   avg interp"
        "   avg Picard"
        "   avg full solve   Picard iters"
    )
    print(
        " (K)       (K)           (K)          (K)                         "
        "(W/cm^3)  (W/cm^3)       (W/cm)        (W/cm)           (s)"
        "          (s)            (s)"
    )

    for bin_size in BIN_SIZES:
        results = results_by_bin[bin_size]
        comparisons = [
            compare_result(candidate, reference, rod_mask)
            for candidate, reference in zip(results, references)
        ]
        interpolation_times = [
            timing
            for result in results
            for timing in result.interpolation_times
        ]
        picard_times = [
            timing
            for result in results
            for timing in result.picard_iteration_times
        ]
        print(
            f"{bin_size:>4.1f}"
            f"{max(item.max_temperature_difference for item in comparisons):>11.3e}"
            f"{np.mean([item.mean_fuel_temperature for item in comparisons]):>15.6f}"
            f"{np.mean([item.mean_fuel_temperature_difference for item in comparisons]):>13.3e}"
            f"{np.mean([item.k_eff for item in comparisons]):>12.8f}"
            f"{np.mean([item.k_eff_difference for item in comparisons]):>13.3e}"
            f"{max(item.max_heat_difference for item in comparisons):>13.3e}"
            f"{np.mean([item.rms_heat_difference for item in comparisons]):>12.3e}"
            f"{np.mean([item.linear_power for item in comparisons]):>15.6f}"
            f"{np.mean([item.linear_power_difference for item in comparisons]):>16.3e}"
            f"{np.mean(interpolation_times):>13.6f}"
            f"{np.mean(picard_times):>14.6f}"
            f"{np.mean([result.full_solve_time for result in results]):>18.6f}"
            f"{np.mean([result.picard_iterations for result in results]):>15.1f}"
        )


def main() -> None:
    results_by_bin = {bin_size: [] for bin_size in BIN_SIZES}
    mat_id_array, _ = build_single_rod_mesh(n=N, quarter=False)
    rod_mask = mat_id_array == 1

    for repetition in range(REPEAT_COUNT):
        seed = BASE_SEED + repetition
        repetition_results = {}

        for bin_size in BIN_SIZES:
            print(
                f"Running repetition {repetition + 1}/{REPEAT_COUNT}, "
                f"bin size {bin_size:g} K, seed {seed}..."
            )
            result = run_full_solve(bin_size, seed)
            repetition_results[bin_size] = result
            results_by_bin[bin_size].append(result)
            print(
                f"  completed: converged={result.converged}, "
                f"Picard iterations={result.picard_iterations}, "
                f"full solve={result.full_solve_time:.3f} s"
            )

        print_detailed_results(repetition, repetition_results, rod_mask)

    print_summary(results_by_bin, rod_mask)


if __name__ == "__main__":
    main()

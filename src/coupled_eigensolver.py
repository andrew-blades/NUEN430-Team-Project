import sys
from pathlib import Path
from time import time
import numpy as np
import scipy as sp
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from meshing.mesh_builder import build_single_rod_mesh
from meshing.property_application import *
from solvers.solver_setups import *
from solvers.diffusion_setups import *
from solvers.heat_generation import normalize_fission_heat
from solvers.interpolator import MGXSInterpolator

VOL_HEAT_RATE = 30 # Fuel-average heat generation, W/cm^3
N = 100
MGXS_DIR = Path(__file__).resolve().parent / "materials" / "mgxs_data" / "k_eff_1" / "mgxs"
BORON_PPM = 17_000 #16488
T_BOUNDARY = 300.0 #K, water and outer boundary are clamped to this before every temperature solve

def solve_coupled_eigensolver(
    N=100,
    mat_id_array=None,
    h_cell=None,
    boron_ppm=BORON_PPM,
    boundary_temperature=T_BOUNDARY,
    volumetric_heat_w_cm3=VOL_HEAT_RATE,
    mgxs_interpolator=None,
    max_eigen_iters=1000,
    eigen_tol=1e-6,
    max_picard_iters=50,
    temperature_tol=1.0,
    k_tol=1e-5,
    relaxation=0.7,
    binning_tolerance=0.8,
):
    """Run the coupled steady-state neutronics/temperature solve.

    When no mesh is supplied, this function builds the same full 100-by-100 rod
    mesh used by the original coupled eigensolver.
    """
    if not isinstance(N, int) or N <= 0:
        raise ValueError("N must be a positive integer")

    if mat_id_array is None:
        mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=False)
    else:
        mat_id_array = np.asarray(mat_id_array)


    mat_id_array_flattened = mat_id_array.ravel(order='C')
    rod_mask = mat_id_array == 1
    rod_mask_flattened = rod_mask.ravel(order='C')

    if mgxs_interpolator is None:
        mgxs_interpolator = MGXSInterpolator(
            [294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800, 1000, 1200],
            [10_000, 16000, 16400, 16500, 17000, 17500, 18000, 25000],
        )

    thermo_props = create_thermoprop_dense_matrices(
        mat_id_array,
        ["density", "specific_heat", "thermal_conductivity"],
        str(Path(__file__).resolve().parents[1]/ "src" / "materials" / "thermophysical.yaml"),
    )
    k_conductivity = thermo_props[2]
    k_x_faces, k_y_faces = harmonic_averager(k_conductivity)

    k_grid, inner_k, west_k, east_k, north_k, south_k = create_column_major_cell_indices(mat_id_array)
    a_Central, a_West, a_East, a_North, a_South = harmonic_averages_to_sparse_entries(k_x_faces, k_y_faces)

    top_boundary = k_grid[0, :].ravel(order='C')
    bottom_boundary = k_grid[-1, :].ravel(order='C')
    left_boundary = k_grid[1:-1, 0].ravel(order='C')
    right_boundary = k_grid[1:-1, -1].ravel(order='C')
    all_boundary_k = np.unique(np.hstack([top_boundary, bottom_boundary, left_boundary, right_boundary]))
    water_k = np.flatnonzero(mat_id_array.ravel(order='C') == 0)
    fixed_k = np.unique(np.hstack([all_boundary_k, water_k]))
    rod_inner_mask = mat_id_array.ravel(order='C')[inner_k] == 1
    rod_inner_k = inner_k[rod_inner_mask]

    rows = np.hstack([rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k, fixed_k])
    cols = np.hstack([rod_inner_k, west_k[rod_inner_mask], east_k[rod_inner_mask], north_k[rod_inner_mask], south_k[rod_inner_mask], fixed_k])
    vals = np.hstack([
        a_Central[rod_inner_mask],
        -a_West[rod_inner_mask],
        -a_East[rod_inner_mask],
        -a_North[rod_inner_mask],
        -a_South[rod_inner_mask],
        np.ones_like(fixed_k, dtype=np.float64),
    ])

    N_cells = mat_id_array.size
    A_temperature = sps.csr_matrix((vals, (rows, cols)), shape=(N_cells, N_cells))
    temperature_solver = spla.splu(A_temperature.tocsc())

    energy_per_fission = 200e6 * 1.60218e-19
    k_entries = []
    average_temperature = []
    temperature_changes = []
    temperature_2D = np.full(mat_id_array.shape, boundary_temperature)
    k_old = None
    mgxs_list = None
    fission_xs = None
    heat_gen_map = None
    linear_power = None
    eigen_iterations = 0
    picard_iterations = 0
    converged = False

    for picard_iter in range(max_picard_iters):
        temperature_1D = temperature_2D.ravel(order='C')
        mgxs_list = mgxs_interpolator.update_xs_by_temperature(
            temperature_1D,
            boron_ppm,
            rod_mask_flattened,
            water_temperature=boundary_temperature,
            binning_tolerance=binning_tolerance,
        )
        G = len(mgxs_list[0][1])
        fission_xs = np.array([
            cell_xs[4] if len(cell_xs) > 4 else np.zeros(G)
            for cell_xs in mgxs_list
        ])
        mgxs_index_array = np.arange(N * N).reshape(mat_id_array.shape)

        A = sps.block_array(
            build_LHS_array(mgxs_list, G, mgxs_index_array, N, h_cell),
            format='csr',
        )
        F = build_F_array(mgxs_list, G, mgxs_index_array, N, h_cell)

        k, phi, eigen_iterations = perform_scaled_power_iteration(
            A,
            F,
            G,
            N,
            max_iters=max_eigen_iters,
            k_0=1.0,
            tol=eigen_tol,
        )
        k_entries.append(k)

        phi, heat_gen_map = normalize_fission_heat(
            phi,
            fission_xs,
            rod_mask,
            volumetric_heat_w_cm3,
            energy_per_fission,
            h_cell,
        )
        linear_power = np.sum(heat_gen_map) * h_cell**2

        b_temperature = np.zeros(N_cells)
        generation = heat_gen_map.ravel(order='C') * h_cell**2
        b_temperature[rod_inner_k] = generation[rod_inner_k]
        b_temperature[fixed_k] = boundary_temperature
        T_new = temperature_solver.solve(b_temperature).reshape(mat_id_array.shape)

        T_change = np.max(np.abs(T_new - temperature_2D))
        temperature_changes.append(T_change)
        temperature_2D = temperature_2D + relaxation * (T_new - temperature_2D)
        average_temperature.append(np.mean(temperature_2D[rod_mask]))
        k_change = np.inf if k_old is None else abs(k - k_old)
        k_old = k
        picard_iterations = picard_iter + 1
        print(
            f"Picard {picard_iterations}: k = {k:.6f}, "
            f"max fuel T = {np.max(temperature_2D[rod_mask]):.2f} K, "
            f"max dT = {T_change:.3e} K, dk = {k_change:.3e}, "
            f"power iterations = {eigen_iterations}"
        )
        if T_change < temperature_tol and k_change < k_tol:
            print(f"Picard loop converged after {picard_iterations} iterations")
            converged = True
            break
    else:
        print(f"Picard loop did not converge after {max_picard_iters} iterations")

    # Recalculate the final eigensolution at the returned temperature field.
    temperature_1D = temperature_2D.ravel(order='C')
    mgxs_list = mgxs_interpolator.update_xs_by_temperature(
        temperature_1D,
        boron_ppm,
        rod_mask_flattened,
        water_temperature=boundary_temperature,
        binning_tolerance=binning_tolerance,
    )
    fission_xs = np.array([
        cell_xs[4] if len(cell_xs) > 4 else np.zeros(G)
        for cell_xs in mgxs_list
    ])
    mgxs_index_array = np.arange(N * N).reshape(mat_id_array.shape)
    A = sps.block_array(
        build_LHS_array(mgxs_list, G, mgxs_index_array, N, h_cell),
        format='csr',
    )
    F = build_F_array(mgxs_list, G, mgxs_index_array, N, h_cell)
    k, phi, eigen_iterations = perform_scaled_power_iteration(
        A,
        F,
        G,
        N,
        max_iters=max_eigen_iters,
        k_0=k,
        tol=eigen_tol,
    )
    phi, heat_gen_map = normalize_fission_heat(
        phi,
        fission_xs,
        rod_mask,
        volumetric_heat_w_cm3,
        energy_per_fission,
        h_cell,
    )
    linear_power = np.sum(heat_gen_map) * h_cell**2
    print(
        f"Final flux recalculation: k = {k:.6f}, "
        f"power iterations = {eigen_iterations}"
    )

    heat_gen_map = heat_gen_map.reshape(mat_id_array.shape)

    print(f"Fuel-average heat generation: {np.mean(heat_gen_map[rod_mask])} W/cm^3")
    print(f"Rod power per unit length: {linear_power} W/cm")
    print(f"Max temperature in rod: {np.max(temperature_2D[rod_mask])}")
    print(f"Min temperature in rod: {np.min(temperature_2D[rod_mask])}")

    return {
        "N": N,
        "G": G,
        "mat_id_array": mat_id_array,
        "h_cell": h_cell,
        "rod_mask": rod_mask,
        "rod_mask_flattened": rod_mask_flattened,
        "temperature_2D": temperature_2D,
        "phi": phi,
        "k": k,
        "heat_gen_map": heat_gen_map,
        "linear_power": linear_power,
        "mgxs_interpolator": mgxs_interpolator,
        "mgxs_list": mgxs_list,
        "fission_xs": fission_xs,
        "boron_ppm": boron_ppm,
        "boundary_temperature": boundary_temperature,
        "eigen_iterations": eigen_iterations,
        "picard_iterations": picard_iterations,
        "converged": converged,
        "k_history": k_entries,
        "temperature_change_history": temperature_changes,
        "average_temperature_history": average_temperature,
    }

def plot_coupled_picard_convergence():
    import matplotlib.pyplot as plt

    eigen_state = solve_coupled_eigensolver(N=50, temperature_tol=1e-3)

    temperature_2D = eigen_state["temperature_2D"]
    rod_mask = eigen_state["rod_mask"]
    k_entries = eigen_state["k_history"]
    temperature_changes = eigen_state["temperature_change_history"]

    #Showing coupled convergence
    plt.imshow(temperature_2D, origin='lower', cmap='hot', interpolation='nearest')
    plt.colorbar(label='Temperature (K)')
    plt.show()

    fig, k_ax = plt.subplots(figsize=(8, 5))
    k_changes = np.abs(np.diff(k_entries))
    k_line, = k_ax.plot( range(1, len(k_entries)), k_changes, color='tab:blue', marker='o', linestyle='-', label=r'$|\Delta k_{eff}|$',)
    k_ax.set_yscale('log')
    k_ax.set_xlabel('Picard iteration')
    k_ax.set_ylabel(r'$|\Delta k_{eff}|$')

    temperature_ax = k_ax.twinx()
    temperature_line, = temperature_ax.plot( range(len(temperature_changes)), temperature_changes, color='tab:red', marker='o', linestyle='-', label=r'Max $\Delta T$ (K)',)
    temperature_ax.set_yscale('log')
    temperature_ax.set_ylabel(r'Max $\Delta T$ (K)')
    k_ax.legend( handles=[k_line, temperature_line], loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False,)
    fig.subplots_adjust(bottom=0.2)
    #plt.savefig('coupled_convergence.svg', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    N_vals = [50,100,200,400,800]
    N_reference = N_vals[-1]*2
    k_vals = []
    reference_eigen_state = solve_coupled_eigensolver(N=N_reference, temperature_tol=1e-9)
    reference_k = reference_eigen_state["k"]

    with open("reference_solution.npy", "wb") as f:
        np.save(f, np.array([np.max(reference_eigen_state["temperature_2D"])]))
        np.save(f, np.array([reference_k]))

    for n in N_vals:
        eigen_state = solve_coupled_eigensolver(N=n, temperature_tol=1e-9)
        k_vals.append(eigen_state["k"])

    k_vals = np.array(k_vals)
    with open("k_vals.npy", "wb") as f:
        np.save(f, k_vals)

    reference_k = np.asarray(reference_k)
    errors = np.array([
        np.linalg.norm(np.asarray(k) - reference_k) / np.linalg.norm(reference_k)
        for k in k_vals
    ])
    orders = np.log(errors[:-1] / errors[1:]) / np.log(np.array(N_vals[1:]) / np.array(N_vals[:-1]))

    import matplotlib.pyplot as plt
    plt.loglog(N_vals, errors, marker='o')
    plt.xlabel('Grid size N')
    plt.ylabel(r'Relative error in $k_{eff}$')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.savefig('k_eff_convergence_study.svg', bbox_inches='tight')
    plt.show()
    print("Observed orders of convergence:", orders)


import sys
from pathlib import Path
import numpy as np
import scipy as sp
import scipy.sparse as sps
from materials.mgxs_data.rag_groups import e_edges
from materials.mgxs_data.mgxs_reader import *
from meshing.mesh_builder import build_single_rod_mesh
from meshing.property_application import *
from solvers.solver_setups import *
from solvers.diffusion_setups import *
from solvers.heat_generation import normalize_fission_heat

k_entries = []
average_temperature = []
N = 100
#Reading cross section data from h5 file
T0 = 300
PPM0 = 17500
water_xs, fuel_xs, edges = mgxs_cont(T0, PPM0, give_energies=True)
print(edges)
mgxs_list = [water_xs, fuel_xs]
G = len(edges) - 1
print(G)

#Setting up material arrays and cell indices
mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=False)
mat_id_array_flattened = mat_id_array.flatten(order='C') #Flattened array of material IDs in column-major order

#Building LHS matrix
LHS_arrays = build_LHS_array(mgxs_list, G, mat_id_array, N, h_cell)
#Convert the list of block rows into a single monolithic sparse matrix. block_array takes a list of lists (block rows) and places block [g][h] at block-row g, block-column h
A = sps.block_array(LHS_arrays, format='csr')
print(f"finished creating A")

#Building RHS matrix (fission)
F = build_F_array(N, mat_id_array, mgxs_list, G, h_cell)
print(f"finished creating F")

#Scaled power iteration for A phi = (1/k) F phi, i.e. k is the dominant eigenvalue of M = A^-1 F.
#Each step applies M to the unit-norm flux and rescales; the scale factor ||M phi|| converges to k.
#Variables: G, N, max_iters, k_0, tol, A, F
k_eff, phi, iterations = perform_scaled_power_iteration(A, F, G, N, max_iters=1000, k_0=1.0, tol=1e-6)
k_entries.append(k_eff)
print(f'k_eff_0 = {k_eff}')
#everything above should only need to be run once so not making it a function for now


def temp_solver(phi, fuel_xs, mat_id_array=mat_id_array, h_cell=h_cell):
    #   Now the flux shape is known for all of the grid. Now we need to assign a magnitude to the overall distribution.
    #   Magnitude scaling must be a scalar multiplier to phi to preserve shape.
    #   To find this scalar multiplier, let us estimate the total power by multiplying the flux by fission cross section for each cell for each energy. 
    #   This gives us the total fission rate per cell. Multiply by energy released per fission. Sum over all cells in the rod. This gives us total power in rod.
    #   Whatever total power we want, we can scale phi by a constant to achieve that power.
    #   Then we apply that power to each cell and solve for steady state temperature distribution. Update cross sections, and its barbeque chicken.

    VOL_HEAT_RATE = 30 # Fuel-average heat generation, W/cm^3

    energy_per_fission = 200e6 * 1.60218e-19 # 200 MeV in Joules
    phi, heat_gen_map = normalize_fission_heat(
        phi, fuel_xs[4], mat_id_array == 1, VOL_HEAT_RATE, energy_per_fission
    )
    # A 2D cross section gives power per unit axial length; h_cell is in cm.
    linear_power = np.sum(heat_gen_map) * h_cell**2
    print(f"Fuel-average heat generation: {np.mean(heat_gen_map[mat_id_array == 1])} W/cm^3")
    print(f"Rod power per unit length: {linear_power} W/cm")

    #Setting up to build temperature solver
    thermo_props = create_thermoprop_dense_matrices(mat_id_array, ["density", "specific_heat", "thermal_conductivity"], "materials/thermophysical.yaml")
    k = thermo_props[2]
    heat_gen_map_flattened = heat_gen_map.ravel(order='C') # W/cm^3
    k_x_faces, k_y_faces = harmonic_averager(k)

    # Extract internal cell indices and their corresponding 1D neighbor indices
    # Central cells (excluding outer boundaries)
    k_grid, inner_k, west_k, east_k, north_k, south_k = create_column_major_cell_indices(mat_id_array)

    #Instead of indices, we will now do basically the same thing but with the harmonically averaged conductivities at the faces
    a_Central, a_West, a_East, a_North, a_South = harmonic_averages_to_sparse_entries(k_x_faces, k_y_faces)

    T_BOUNDARY = 300.0 #K

    top_boundary    = k_grid[0, :].ravel(order='C')
    bottom_boundary = k_grid[-1, :].ravel(order='C')
    left_boundary   = k_grid[1:-1, 0].ravel(order='C')
    right_boundary  = k_grid[1:-1, -1].ravel(order='C')
    all_boundary_k = np.unique(np.hstack([top_boundary, bottom_boundary, left_boundary, right_boundary])) #Unique 1D indices of all boundary cells
    water_k = np.flatnonzero(mat_id_array.ravel(order='C') == 0)
    rod_k = np.flatnonzero(mat_id_array.ravel(order='C') == 1)
    fixed_k = np.unique(np.hstack([all_boundary_k, water_k]))
    rod_inner_mask = mat_id_array.ravel(order='C')[inner_k] == 1
    rod_inner_k = inner_k[rod_inner_mask]

    #Concatenate triplets (row, col, value)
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

    # 5. Build full CSR matrix of size (N, N)
    N_N = mat_id_array.size
    A_temperature = sps.csr_matrix((vals, (rows, cols)), shape=(N_N, N_N))
    b_temperature = np.zeros(N_N)
    generation = heat_gen_map_flattened*h_cell**2
    b_temperature[rod_inner_k] = generation[rod_inner_k]
    b_temperature[fixed_k] = T_BOUNDARY


    # Solve the linear system
    T = sp.sparse.linalg.spsolve(A_temperature, b_temperature)
    T_min = np.min(T[rod_k])
    T_max = np.max(T[rod_k])
    print(f"Max temperature in rod: {T_max}")
    print(f"Min temperature in rod: {T_min}")


    # Reshape the solution back to the 2D mesh
    Temperature_2D = T.reshape(mat_id_array.shape)

    print(Temperature_2D)

    return Temperature_2D

def sparse_heat_map(Temp_map):
    # #heat map
    import matplotlib.pyplot as plt
    plt.imshow(Temp_map.toarray()+300, origin='lower', cmap='hot', interpolation='nearest')
    plt.colorbar(label='Temperature (K)')
    plt.show()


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

k_entries = []
average_temperature = []
VOL_HEAT_RATE = 30 # Fuel-average heat generation, W/cm^3
N = 100
MGXS_DIR = Path(__file__).resolve().parent / "materials" / "mgxs_data" / "k_eff_1" / "mgxs"
BORON_PPM = 17250 #16488
T_BOUNDARY = 300.0 #K, water and outer boundary are clamped to this before every temperature solve

#Instantiate interpolator
mgxs_interpolator = MGXSInterpolator([294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800, 1000, 1200], [17000, 17500, 18000])

#Setting up material arrays and cell indices
mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=False)
mat_id_array_flattened = mat_id_array.flatten(order='C') #Flattened array of material IDs in column-major order
rod_mask = mat_id_array == 1
rod_mask_flattened = rod_mask.ravel(order='C')



#Setting up to build temperature solver. Conductivities depend only on the materials, so the temperature matrix is built and factorized once.
thermo_props = create_thermoprop_dense_matrices(mat_id_array, ["density", "specific_heat", "thermal_conductivity"], "materials/thermophysical.yaml")
k_conductivity = thermo_props[2]
k_x_faces, k_y_faces = harmonic_averager(k_conductivity)

# Extract internal cell indices and their corresponding 1D neighbor indices
# Central cells (excluding outer boundaries)
k_grid, inner_k, west_k, east_k, north_k, south_k = create_column_major_cell_indices(mat_id_array)

#Instead of indices, we will now do basically the same thing but with the harmonically averaged conductivities at the faces
a_Central, a_West, a_East, a_North, a_South = harmonic_averages_to_sparse_entries(k_x_faces, k_y_faces)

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

# 5. Build full CSR matrix of size (N_cells, N_cells). It does not depend on the temperature, so it is factorized once and reused by the Picard loop
N_cells = mat_id_array.size
A_temperature = sps.csr_matrix((vals, (rows, cols)), shape=(N_cells, N_cells))
temperature_solver = spla.splu(A_temperature.tocsc())


# ======================================================================================================
# Picard loop (temperature <-> neutronics)
#   1. interpolate A, F (and the fission cross section) to the current fuel temperature field
#   2. solve the eigenvalue problem for the flux shape and k
#   3. scale the flux to the requested power and get the heat generation map
#   4. solve the steady state temperature distribution (water and boundary pinned to T_BOUNDARY)
#   5. relax and check convergence on the fuel temperature and k; repeat
# ======================================================================================================
energy_per_fission = 200e6 * 1.60218e-19 # 200 MeV in Joules
MAX_PICARD_ITERS = 50
TEMPERATURE_TOL = 1.0 # K, max change of any cell temperature between iterations
K_TOL = 1e-5
RELAXATION = 0.7 # 1.0 = no relaxation; lower values damp the temperature update

def temp_solver(temperature_2D, phi, fission_xs):          
    #occurs later in the picard loop, that is why the steps start at 3                              
    # 3. Flux shape is known; the magnitude is set from the fuel-average heat generation.
    #  The scaling is a scalar multiplier on phi so the shape is preserved.              
    phi, heat_gen_map = normalize_fission_heat(                                          
        phi, fission_xs, rod_mask, VOL_HEAT_RATE, energy_per_fission, h_cell             
    )                                                                                    
    # A 2D cross section gives power per unit axial length; h_cell is in cm.             
    linear_power = np.sum(heat_gen_map) * h_cell**2                                      
    # 4. Temperature solve                                                               
    b_temperature = np.zeros(N_cells)                                                    
    generation = heat_gen_map.ravel(order='C') * h_cell**2 # W/cm^3 -> W/cm              
    b_temperature[rod_inner_k] = generation[rod_inner_k]                                 
    b_temperature[fixed_k] = T_BOUNDARY                                                  
    T_new = temperature_solver.solve(b_temperature).reshape(mat_id_array.shape)          
    #5. Relax                                                                            
    T_change = np.max(np.abs(T_new - temperature_2D))                                    
    temperature_2D = temperature_2D + RELAXATION * (T_new - temperature_2D)
                  
    return temperature_2D, linear_power, T_change, heat_gen_map                          

temperature_2D = np.full(mat_id_array.shape, T_BOUNDARY) #Starting guess, uniform temperature
k_old = None
for picard_iter in range(MAX_PICARD_ITERS):

    temperature_1D = temperature_2D.ravel(order='C')
    #time_start_interp = time()
    mgxs_list = mgxs_interpolator.update_xs_by_temperature(
        temperature_1D,
        BORON_PPM,
        rod_mask_flattened,
        water_temperature = T_BOUNDARY,
        binning_tolerance = 0.1
    )
    #time_end_interp = time()
    #print(f"Interpolation time: {time_end_interp - time_start_interp:.3f} s")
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

    k, phi, iterations = perform_scaled_power_iteration(A, F, G, N, max_iters=1000, k_0=1.0, tol=1e-6)
    k_entries.append(k)
                          
    # 6. check convergence
    temperature_2D, linear_power, T_change, heat_gen_map = temp_solver(temperature_2D, phi, fission_xs)
    average_temperature.append(np.mean(temperature_2D[rod_mask]))
    k_change = np.inf if k_old is None else abs(k - k_old)
    k_old = k
    print(f"Picard {picard_iter + 1}: k = {k:.6f}, max fuel T = {np.max(temperature_2D[rod_mask]):.2f} K, "
          f"max dT = {T_change:.3e} K, dk = {k_change:.3e}, power iterations = {iterations}")
    if T_change < TEMPERATURE_TOL and k_change < K_TOL:
        print(f"Picard loop converged after {picard_iter + 1} iterations")
        break
else:
    print(f"Picard loop did not converge after {MAX_PICARD_ITERS} iterations")
# ====================================== end of Picard loop ============================================
heat_gen_map = heat_gen_map.reshape(mat_id_array.shape)

print(f"Fuel-average heat generation: {np.mean(heat_gen_map[rod_mask])} W/cm^3")
print(f"Rod power per unit length: {linear_power} W/cm")
print(f"Max temperature in rod: {np.max(temperature_2D[rod_mask])}")
print(f"Min temperature in rod: {np.min(temperature_2D[rod_mask])}")

# #heat map
import matplotlib.pyplot as plt
plt.imshow(temperature_2D, origin='lower', cmap='hot', interpolation='nearest')
plt.colorbar(label='Temperature (K)')
plt.show()


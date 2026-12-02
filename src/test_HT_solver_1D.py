from time import time
from pathlib import Path

import numpy as np
from GCI.Eca_Hoekstra import calculate_h, perform_Eca_decision_tree
import scipy as sp
import yaml
from meshing.property_application import create_thermoprop_dense_matrices
from meshing.mesh_builder import build_single_rod_mesh, build_square_rod
from scipy.sparse import csr_matrix


"""
Using CPU
Sparse Pentadiagonal
Boundary Condition - outside border = 300 K
"""

def run_heat_solver(N):

    rod_mesh, h = build_square_rod(n=N)
    #flatten rod_mesh to 1D without copying memory
    rod_mesh_flattened = rod_mesh.ravel(order='C')
    thermo_props = create_thermoprop_dense_matrices(rod_mesh, ["density", "specific_heat", "thermal_conductivity"], "src/materials/thermophysical.yaml")
    k = thermo_props[2]

    heat_generation_key = np.asarray([0,30]) #W/m^3, to be masked onto rod_mesh
    volumetric_heat_gen_map = heat_generation_key[rod_mesh]
    vol_heat_flattened = volumetric_heat_gen_map.ravel(order='C')

    #Harmonic averaging the conductivity of cells
    #2 times (all but rightmost column times all but left most column) / (sum of the two) gives the harmonic mean. Repeats this for every row
    #Aka, 2 * left*right / (left + right)
    k_x_faces = 2.0 * (k[:, :-1] * k[:, 1:]) / (k[:, :-1] + k[:, 1:])
    #2 times (all but last row times all but first row) / (sum of the two) gives the harmonic mean. Repeats this for every column
    #Aka, 2 * top*bottom / (top + bottom)
    k_y_faces = 2.0 * (k[:-1, :] * k[1:, :]) / (k[:-1, :] + k[1:, :])


    grid_i, grid_j = np.meshgrid(np.arange(rod_mesh.shape[0]), np.arange(rod_mesh.shape[1]), indexing='ij')
    k_grid = grid_i *rod_mesh.shape[1] + grid_j #k is going to be the index of our 2D -> 1D mapping

    # Extract internal cell indices and their corresponding 1D neighbor indices
    # Central cells (excluding outer boundaries)
    inner_k = k_grid[1:-1, 1:-1].ravel(order='C') #1D indices of internal cells
    west_k  = k_grid[1:-1, :-2].ravel(order='C') #1D indices of cells that are the west neighbor to inner_k
    east_k  = k_grid[1:-1, 2:].ravel(order='C') #1D indices of cells that are the east neighbor to inner_k
    north_k = k_grid[:-2, 1:-1].ravel(order='C') #1D indices of cells that are the north neighbor to inner_k
    south_k = k_grid[2:, 1:-1].ravel(order='C') #1D indices of cells that are the south neighbor to inner_k

    #Instead of indices, we will now do basically the same thing but with the harmonically averaged conductivities at the faces
    a_W = k_x_faces[1:-1, :-1].ravel()
    a_E = k_x_faces[1:-1, 1:].ravel()
    a_N = k_y_faces[:-1, 1:-1].ravel()
    a_S = k_y_faces[1:, 1:-1].ravel()
    a_P = a_W + a_E + a_N + a_S #Central coefficient for each internal cell, sum of neighboring face conductivities


    #Applying a face-value Dirichlet boundary condition: the outer face of every boundary cell is held at T_BOUNDARY
    #Boundary cells are solved like interior cells, they just have 1 (edge) or 2 (corner) fewer neighbors
    T_BOUNDARY = 300.0 #K
    k_flat = k.ravel(order='C')
    water_k = np.flatnonzero(rod_mesh_flattened == 0)
    rod_k = np.flatnonzero(rod_mesh_flattened == 1)
    rod_inner_mask = np.ones(inner_k.shape, dtype=bool) #solve every interior cell
    rod_inner_k = inner_k

    #Each group is (1D cell indices, [(neighbor 1D indices, face coefficients) for each existing neighbor], number of missing neighbors)
    #Edge cells (excluding corners), each missing 1 neighbor
    top_edge    = (k_grid[0, 1:-1],  [(k_grid[0, :-2],  k_x_faces[0, :-1]),  (k_grid[0, 2:],   k_x_faces[0, 1:]),   (k_grid[1, 1:-1],  k_y_faces[0, 1:-1])],  1) #no north neighbor
    bottom_edge = (k_grid[-1, 1:-1], [(k_grid[-1, :-2], k_x_faces[-1, :-1]), (k_grid[-1, 2:],  k_x_faces[-1, 1:]),  (k_grid[-2, 1:-1], k_y_faces[-1, 1:-1])], 1) #no south neighbor
    left_edge   = (k_grid[1:-1, 0],  [(k_grid[:-2, 0],  k_y_faces[:-1, 0]),  (k_grid[2:, 0],   k_y_faces[1:, 0]),   (k_grid[1:-1, 1],  k_x_faces[1:-1, 0])],  1) #no west neighbor
    right_edge  = (k_grid[1:-1, -1], [(k_grid[:-2, -1], k_y_faces[:-1, -1]), (k_grid[2:, -1],  k_y_faces[1:, -1]),  (k_grid[1:-1, -2], k_x_faces[1:-1, -1])], 1) #no east neighbor
    #Corner cells (top left, top right, bottom left, bottom right), each missing 2 neighbors
    #Every corner has exactly 1 horizontal and 1 vertical neighbor that exist, so the 4 corners can share a group
    corner_i = np.array([0, 0, -1, -1])
    corner_j = np.array([0, -1, 0, -1])
    corner_horizontal_j = np.array([1, -2, 1, -2]) #column of the existing east/west neighbor
    corner_vertical_i = np.array([1, 1, -2, -2]) #row of the existing north/south neighbor
    corners = (k_grid[corner_i, corner_j],
               [(k_grid[corner_i, corner_horizontal_j], k_x_faces[corner_i, corner_j]),
                (k_grid[corner_vertical_i, corner_j],   k_y_faces[corner_i, corner_j])],
               2)
    boundary_groups = [top_edge, bottom_edge, left_edge, right_edge, corners]

    #Concatenate triplets (row, col, value)
    rows = [rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k]
    cols = [rod_inner_k, west_k[rod_inner_mask], east_k[rod_inner_mask], north_k[rod_inner_mask], south_k[rod_inner_mask]]
    vals = [
        a_P[rod_inner_mask],
        -a_W[rod_inner_mask],
        -a_E[rod_inner_mask],
        -a_N[rod_inner_mask],
        -a_S[rod_inner_mask],
    ]

    N = rod_mesh.size
    generation = vol_heat_flattened*h**2
    b = generation.astype(np.float64) #every cell is now solved, so every cell has generation
    for cell_k, neighbors, n_missing in boundary_groups:
        #The boundary face is h/2 from the cell center, so its coefficient is k_cell * h / (h/2) = 2*k_cell (same scaling as the face coefficients above)
        a_B = n_missing * 2.0 * k_flat[cell_k]
        a_P_boundary = sum(a_nb for _, a_nb in neighbors) + a_B #Central coefficient includes the boundary face(s)
        rows += [cell_k] * (1 + len(neighbors))
        cols += [cell_k] + [nb_k for nb_k, _ in neighbors]
        vals += [a_P_boundary] + [-a_nb for _, a_nb in neighbors]
        b[cell_k] += a_B * T_BOUNDARY

    # 5. Build full CSR matrix of size (N, N)
    A = csr_matrix((np.hstack(vals), (np.hstack(rows), np.hstack(cols))), shape=(N, N))

    # Solve the linear system
    T = sp.sparse.linalg.spsolve(A, b)
    T_min = np.min(T[rod_k])
    T_max = np.max(T[rod_k])
    print(f"Max temperature in rod: {T_max}")
    print(f"Min temperature in rod: {T_min}")

    # #plot the temperature
    # from matplotlib import pyplot as plt
    # plt.figure()
    # plt.imshow(T.reshape(rod_mesh.shape), origin='lower', cmap='hot')
    # plt.colorbar(label='Temperature')
    # plt.title('Temperature Distribution in Rod')
    # plt.show()
    return T_max, T_min

with (Path("src/meshing/dimensions.yaml")).open("r") as f:
    dims = yaml.safe_load(f)
    ROD_DIAMETER = dims["rod_diameter"]
    ROD_PITCH = dims["rod_pitch"]

VOLUME = ROD_PITCH**2    
N = [800,400,200,100]
h, ref_metric = calculate_h(VOLUME, np.array(N)**2)
T_maxes, T_mins = [], []
for n in N:
    time_start = time()
    T_max, T_min = run_heat_solver(n)
    T_maxes.append(T_max)
    T_mins.append(T_min)
    time_end = time()
    print(f"Time taken for N = {n}: {time_end - time_start} seconds")


uncertainty_phi, phi_fit, stdv_chosen, safety_factor, range_param, p_chosen, error_phi = perform_Eca_decision_tree(T_maxes, h)

print(f"Chosen p: {p_chosen}")


# run_heat_solver(50)
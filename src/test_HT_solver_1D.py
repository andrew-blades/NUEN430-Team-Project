from time import time
from pathlib import Path

import numpy as np
from GCI.Eca_Hoekstra import calculate_h, perform_Eca_decision_tree
import scipy as sp
import yaml
from meshing.property_application import create_thermoprop_dense_matrices
from meshing.mesh_builder import build_single_rod_mesh
from scipy.sparse import csr_matrix


"""
Using CPU
Sparse Pentadiagonal
Boundary Condition - outside border = 300 K
"""

def run_heat_solver(N):

    rod_mesh, h = build_single_rod_mesh(n=N)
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


    #Applying a Dirichlet boundary condition to the outer bounds
    T_BOUNDARY = 300.0 #K
    # Grabbing indices of the boundary cells
    top_boundary    = k_grid[0, :].ravel(order='C')
    bottom_boundary = k_grid[-1, :].ravel(order='C')
    left_boundary   = k_grid[1:-1, 0].ravel(order='C')
    right_boundary  = k_grid[1:-1, -1].ravel(order='C')
    all_boundary_k = np.unique(np.hstack([top_boundary, bottom_boundary, left_boundary, right_boundary])) #Unique 1D indices of all boundary cells
    water_k = np.flatnonzero(rod_mesh_flattened == 0)
    rod_k = np.flatnonzero(rod_mesh_flattened == 1)
    fixed_k = np.unique(np.hstack([all_boundary_k, water_k]))
    rod_inner_mask = rod_mesh_flattened[inner_k] == 1
    rod_inner_k = inner_k[rod_inner_mask]

    #Concatenate triplets (row, col, value)
    rows = np.hstack([rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k, rod_inner_k, fixed_k])
    cols = np.hstack([rod_inner_k, west_k[rod_inner_mask], east_k[rod_inner_mask], north_k[rod_inner_mask], south_k[rod_inner_mask], fixed_k])
    vals = np.hstack([
        a_P[rod_inner_mask],
        -a_W[rod_inner_mask],
        -a_E[rod_inner_mask],
        -a_N[rod_inner_mask],
        -a_S[rod_inner_mask],
        np.ones_like(fixed_k, dtype=np.float64),
    ])

    # 5. Build full CSR matrix of size (N, N)
    N = rod_mesh.size
    A = csr_matrix((vals, (rows, cols)), shape=(N, N))
    b = np.zeros(N)
    generation = vol_heat_flattened*h**2
    b[rod_inner_k] = generation[rod_inner_k]
    b[fixed_k] = T_BOUNDARY

    # Solve the linear system
    T = sp.sparse.linalg.spsolve(A, b)
    T_min = np.min(T[rod_k])
    T_max = np.max(T[rod_k])
    print(f"Max temperature in rod: {T_max}")
    print(f"Min temperature in rod: {T_min}")
    return T_max, T_min

with (Path("C:/Users/andrewblades/Documents/NUEN430-Team-Project/src/meshing/dimensions.yaml")).open("r") as f:
    dims = yaml.safe_load(f)
    ROD_DIAMETER = dims["rod_diameter"]
    ROD_PITCH = dims["rod_pitch"]

VOLUME = ROD_PITCH**2    
N = [1600,3200,6400,12800]
h, ref_metric = calculate_h(VOLUME, np.array(N))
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



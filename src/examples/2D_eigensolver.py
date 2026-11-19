import sys
from pathlib import Path
import numpy as np
import scipy as sp
import scipy.sparse as sps

script_dir = Path(__file__).resolve().parent.parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

#import logging
from materials.mgxs_data.rag_groups import e_edges
from materials.mgxs_data.mgxs_reader import *
from meshing.mesh_builder import build_single_rod_mesh
from solvers.solver_setups import *
from solvers.diffusion_setups import *


N = 50
#Reading cross section data from h5 file
water_xs, fuel_xs, edges = mgxs_cont(300, 700, as_list=True)
print(edges)
mgxs_list = [water_xs, fuel_xs]
G = len(edges) - 1
print(G)

#Setting up material arrays and cell indices
mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=True)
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
k, phi, iterations = perform_scaled_power_iteration(A, F, G, N, max_iters=1000, k_0=1.0, tol=1e-6)

print(f"Converged eigenvalue: {k}")
print(f"Converged flux: {phi}")
print(f"Converged after {iterations} iterations")


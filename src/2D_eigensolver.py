import numpy as np
import scipy as sp
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import cupy as cp
import cupyx.scipy.sparse as cpsp
import cupyx.scipy.sparse.linalg as cpspla
import pprint 
#import logging
from materials.mgxs_data.rag_groups import e_edges
from materials.mgxs_data.mgxs_reader import *
from meshing.mesh_builder import build_single_rod_mesh
from solvers.solver_setups import *

N = 100
#Reading cross section data from h5 file
water_xs, fuel_xs, edges = mgxs_cont(300, 700, as_list=True)
print(edges)
mgxs_list = [water_xs, fuel_xs]
G = len(edges) - 1
print(G)

#Setting up material arrays and cell indices
mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=True)
mat_id_array_flattened = mat_id_array.flatten(order='C') #Flattened array of material IDs in column-major order

#TODO #1
#Eventually I want to define a stencil for A, and have the build functions only update the values of A.
#This way if a value along the pentadiagonal happens to be 0, it gets included as a zero instead of going missing
#This will be important for interpolation between LHS matrices at different temperatures once they have already been built.

def build_penta_diagonal_matrix(N:int, id_array:np.ndarray, mgxs:list, scatter_diags:list, g:int, h_cell:float):
    """Builds a penta-diagonal sparse matrix for a given group and material configuration, with reflective (zero-current) boundaries on all outer faces. Only to be used when source group matches the current group (diagonal scattering terms)

    Args:
        N (int): Number of spatial cells along one dimension (assumes square grid)
        id_array (np.ndarray): N x N array of material IDs for each cell, in row-major order
        mgxs (list): List of multi-group cross section data for each material, [scatter, absorption, total, D, ...]. The order of materials should match the IDs in id_array
        scatter_diags (list): Dense 1D arrays of the g->g scattering cross sections (m[0].diagonal()) for each material, computed once outside the group loop. Same order as mgxs
        g (int): Index of the current group for which the matrix is being built
        h_cell (float): Cell length (assumed square cells)
    Returns:
        sps.csr_array: Sparse matrix representing the penta-diagonal operator for the given material and cross section data
    """
    #mgxs[0] is water = m, m[0] is the scattering matrix, [2] is total, [3] is diffusion coeffs; g is the value at energy group g
    #Applies to all materials in mgxs list
    diffusion_coeffs = np.array([material[3][0, g] for material in mgxs]) #the reader returns dense (1, G) row vectors for non-scattering data
    total_coeffs = np.array([material[2][0, g] for material in mgxs])
    sig_s_gg_coeffs = np.array([material[g] for material in scatter_diags])
    # obtain scattering from g->g
    scattering_g_to_g = sig_s_gg_coeffs[id_array]
    # obtain removal cross section
    total = total_coeffs[id_array]
    removal = ((total-scattering_g_to_g)*h_cell**2).ravel(order='C')

    # obtaining the harmonically averaged diffusion coefficients for the sparse matrix construction
    applied_D_coeffs = diffusion_coeffs[id_array] #Applies the diffusion coefficients
    d_hat_x, d_hat_y = harmonic_averager(applied_D_coeffs) # shapes (N, N-1) and (N-1, N)

    #Reflective boundary condition: zero net current through the outer faces, J = -D dphi/dn = 0.
    #In the finite-volume balance this removes the boundary-face coupling (equivalent to a ghost cell with phi_ghost = phi_cell),
    #so the boundary face coefficients are zero. This also zeroes the entries that would wrap across rows in the flattened ordering.
    D_west = np.zeros((N, N)); D_west[:, 1:] = d_hat_x
    D_east = np.zeros((N, N)); D_east[:, :-1] = d_hat_x
    D_north = np.zeros((N, N)); D_north[1:, :] = d_hat_y
    D_south = np.zeros((N, N)); D_south[:-1, :] = d_hat_y
    positive_diffusion_and_removal = (D_west + D_east + D_north + D_south).ravel(order='C') + removal #Add removal to center diagonal of the sparse matrix
    D_west, D_east, D_north, D_south = (d.ravel(order='C') for d in (D_west, D_east, D_north, D_south))

    # Construct the sparse matrix using the penta-diagonal entries. Cell (i, j) has k = i*N + j, north is row i-1 (k-N), south is row i+1 (k+N)
    diagonals = [positive_diffusion_and_removal, -D_west[1:], -D_east[:-1], -D_north[N:], -D_south[:-N]]
    offsets = [0, -1, 1, -N, N]
    block_A = sps.diags(diagonals, offsets, shape=(N*N, N*N), format='csr')
    return block_A


def build_off_diagonal_scattering_matrix(N:int, id_array:np.ndarray, mgxs:list, g:int, h:int, h_cell:float):
    #Grab scattering coefficient of h->g for each material
    sig_s_hg_coeffs = np.array([material[0][g, h] for material in mgxs])
    sig_s_hg = sig_s_hg_coeffs[id_array].ravel(order='C')

    block_A = sps.diags(-sig_s_hg*h_cell**2, 0, shape=(N*N, N*N), format='csr')
    return block_A
    
def build_fission_group(N:int, id_array:np.ndarray, mgxs:list, g:int, h:int, h_cell:float):
    """Builds the fission block F_gh = diag_P(chi_g * (nu*Sigma_f)_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Only the fuel is fissionable, so chi_g is a single scalar and water cells have nu*Sigma_f = 0."""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
    nu_sigma_f_coeffs = np.array([material[6][0, h] if len(material) > 6 else 0.0 for material in mgxs])
    nu_sigma_f = nu_sigma_f_coeffs[id_array].ravel(order='C')
    #chi_g as a scalar, taken from the fuel (index 5)
    chi_g = mgxs[1][5][0, g]

    block_F = sps.diags(chi_g*nu_sigma_f*h_cell**2, 0, shape=(N*N, N*N), format='csr')

    return block_F



#Building LHS matrix

scatter_diags = [m[0].diagonal() for m in mgxs_list] #g->g scattering, extracted once per material rather than indexed per group
# TODO: #2 Skip h->g pairs with zero scattering in every material and append None instead of building empty sparse blocks.
# TODO: #3 Replace the per-group-pair loop with block_diag for the within-group blocks plus summed Kronecker products for off-diagonal scattering.
LHS_arrays = np.empty((G, G), dtype=object)
for g in range(G): #recieving group
    for h in range(G): #source group
        if g == h:
            #Build penta diagonal, spatial scattering matrix
            LHS_arrays[g, h] = build_penta_diagonal_matrix(N, mat_id_array, mgxs_list, scatter_diags, g, h_cell)
            pass
        else:
            #Build off-diagonal scattering matrix
            LHS_arrays[g, h] = build_off_diagonal_scattering_matrix(N, mat_id_array, mgxs_list, g, h, h_cell)
            pass


#Convert the list of block rows into a single monolithic sparse matrix. block_array takes a list of lists (block rows) and places block [g][h] at block-row g, block-column h
A = sps.block_array(LHS_arrays, format='csr')
print(f"finished creating A")

#Building RHS matrix (fission)
#TODO build F as as one Kronecker product, kron(chi_col, nu_sigma_f_row) with the spatial diagonal, instead of 130,000 separate blocks
RHS_arrays = np.empty((G, G), dtype=object)
for g in range(G): #receiving group
    for h in range(G):
        RHS_arrays[g, h] = build_fission_group(N, mat_id_array, mgxs_list, g, h, h_cell)

F = sps.block_array(RHS_arrays, format='csr')
print(f"finished creating F")

#Scaled power iteration for A phi = (1/k) F phi, i.e. k is the dominant eigenvalue of M = A^-1 F.
#Each step applies M to the unit-norm flux and rescales; the scale factor ||M phi|| converges to k.
#A_lu = spla.splu(A.tocsc()) #Factorized once, reused every iteration
print(f"finished factorizing A")
#FIXME #5 keff is off by ~12% compared to openmc output. This should be investigated
phi = np.random.rand(G*N*N)
phi /= np.linalg.norm(phi)
k = 1.0 #Initial guess for the eigenvalue
max_iters = 1000
tol = 1e-6

for it in range(max_iters):
    k_old = k
    phi_new = spla.spsolve(A, F @ phi)
    k = np.linalg.norm(phi_new)
    phi_new /= k
    flux_err = np.linalg.norm(phi_new - phi)
    phi = phi_new
    #print(f"iter {it}: k = {k:.8f}, flux change = {flux_err:.3e}")
    if flux_err < tol and abs(k - k_old) < tol:
        print(f"Converged eigenvalue: {k}")
        print(f"Converged flux: {phi}")
        print(f"Converged after {it+1} iterations")
        break
    else:
        if it == max_iters - 1:
            print(f"Did not converge after {max_iters} iterations")
            print(f"Last eigenvalue: {k}")
            print(f"Last flux: {phi}")
            break

        


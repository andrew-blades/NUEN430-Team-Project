import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

def build_delayed_fission_experimental(N:int, id_array:np.ndarray, mgxs:list, g:int, h:int, h_cell:float, beta:np.ndarray):
    #copied from build_fission_groups with necessary modifications to make it spit out delayed precursors
    #TODO consider changing to use nu-delayed-fission from open-mc instead of the current approximation
    """Builds the fission block F_gh = diag_P(beta * (nu*Sigma_f)_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Only the fuel is fissionable, so chi_g is a single scalar and water cells have nu*Sigma_f = 0.
    beta in current iteration should a be a vector (no energy groups splitting)
    experimental because I don't know how the 2d passed to diags will work"""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
    nu_sigma_f_coeffs = np.array([material[6][0, h] if len(material) > 6 else 0.0 for material in mgxs])
    nu_sigma_f = nu_sigma_f_coeffs[id_array].ravel(order='C')

    #should return a matrix of shape n_d, n_g
    #block_F = sps.csr_array(beta@(nu_sigma_f*h_cell**2).T)
    #TODO will diagonals still work now that fission is a 2d not a vector? My suspicion is no
    block_F = sps.diags(beta@(nu_sigma_f*h_cell**2).T, 0, shape=(N*N, N*N), format='csr')

    return block_F

def build_delayed_fission(N:int, id_array:np.ndarray, mgxs:list, g:int, h:int, h_cell:float, beta:float):
    #copied from build_fission_groups with necessary modifications to make it spit out delayed precursors
    #TODO consider changing to use nu-delayed-fission from open-mc instead of the current approximation
    """Builds the fission block F_gh = diag_P(beta * (nu*Sigma_f)_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Only the fuel is fissionable, so chi_g is a single scalar and water cells have nu*Sigma_f = 0.
    beta in current iteration should a be a float for only one delayed group. This means this function will be needed to be run for each delayed group seperately"""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
    nu_sigma_f_coeffs = np.array([material[6][0, h] if len(material) > 6 else 0.0 for material in mgxs])
    nu_sigma_f = nu_sigma_f_coeffs[id_array].ravel(order='C')

    block_F = sps.diags(beta*(nu_sigma_f*h_cell**2).T, 0, shape=(N*N, N*N), format='csr')

    return block_F

def build_f_d_array(N, mat_id_array, mgxs_list, G, h_cell, beta):
    #copied from build_F_array changed only to accept the new build_delayed_fission
    """Builds the full fission matrix F for the multi-group diffusion problem.

    Parameters:
    N : int
        Number of cells in one spatial dimension (assumes square grid).
    mat_id_array : np.ndarray
        Array of material IDs for each spatial cell.
    mgxs_list : list
        List of MGXS data for each material.
    G : int
        Number of energy groups.
    h_cell : float
        Cell width.

    Returns:
    F : scipy.sparse.csr_matrix
        Full fission matrix assembled from the fission blocks.
    """
    RHS_arrays = np.empty((G, G), dtype=object)
    for g in range(G): #receiving group
        for h in range(G):
            RHS_arrays[g, h] = build_delayed_fission(N, mat_id_array, mgxs_list, g, h, h_cell, beta)

    #TODO does this need modification to accept the 2D array?
    f = sps.block_array(RHS_arrays, format='csr')
    return f
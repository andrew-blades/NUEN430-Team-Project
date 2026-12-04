import numpy as np
import scipy.sparse as sps
from .solver_setups import harmonic_averager
import scipy.sparse.linalg as spla

#TODO #1
#Eventually I want to define a stencil for A, and have the build functions only update the values of A.
#This way if a value along the pentadiagonal happens to be 0, it gets included as a zero instead of going missing
#This will be important for interpolation between LHS matrices at different temperatures once they have already been built.
def build_penta_diagonal_matrix(N:int, id_array:np.ndarray, mgxs:list, scatter_diags:list, g:int, h_cell:float):
    """Builds a penta-diagonal sparse matrix for a given group and material configuration, with reflective (zero-current) boundaries on all outer faces. Only to be used when source group matches the current group (diagonal scattering terms)

    Args:
        N (int): Number of spatial cells along one dimension (assumes square grid)
        id_array (np.ndarray): N x N array indexing entries in mgxs for each cell
        mgxs (list): Multi-group cross section records for materials or individual cells, ordered as [scatter, absorption, total, D, ...]
        scatter_diags (list): Dense 1D arrays of the g->g scattering cross sections (m[0].diagonal()) for each MGXS entry, computed once outside the group loop
        g (int): Index of the current group for which the matrix is being built
        h_cell (float): Cell length (assumed square cells)
    Returns:
        sps.csr_array: Sparse matrix representing the penta-diagonal operator for the given material and cross section data
    """
    #mgxs[0] is water = m, m[0] is the scattering matrix, [2] is total, [3] is diffusion coeffs; g is the value at energy group g
    #Applies to all materials in mgxs list
    diffusion_coeffs = np.array([material[3][g] for material in mgxs]) #the reader returns dense (1, G) row vectors for non-scattering data
    total_coeffs = np.array([material[2][g] for material in mgxs])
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
    
def build_fission_group(N:int, id_array:np.ndarray, mgxs:list, g:int, h:int, h_cell:float, prompt_factor:float):
    """Builds the fission block F_gh = diag_P(chi_g * (nu*Sigma_f)_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Water records have no fission data, so both chi and nu*Sigma_f are zero in water cells."""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
    nu_sigma_f_coeffs = np.array([material[6][h] if len(material) > 6 else 0.0 for material in mgxs])
    chi_coeffs = np.array([material[5][g] if len(material) > 5 else 0.0 for material in mgxs])
    nu_sigma_f = nu_sigma_f_coeffs[id_array].ravel(order='C')
    chi = chi_coeffs[id_array].ravel(order='C')

    block_F = sps.diags(chi*nu_sigma_f*prompt_factor*h_cell**2, 0, shape=(N*N, N*N), format='csr')

    return block_F

def build_LHS_array(mgxs_list, G, mat_id_array, N, h_cell):
    """Builds the array of LHS blocks for the multi-group diffusion problem.

    Parameters:
    mgxs_list : list
        List of MGXS data for each cell.
    G : int
        Number of energy groups.
    mat_id_array : np.ndarray
        Array indexing MGXS entries for each spatial cell.
    N : int
        Number of cells in one spatial dimension (assumes square grid).
    h_cell : float
        Cell width.

    Returns:
    LHS_arrays : np.ndarray
        Array of shape (G, G) containing the LHS blocks for each group pair.
    """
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
    return LHS_arrays

#TODO build F as as one Kronecker product, kron(chi_col, nu_sigma_f_row) with the spatial diagonal, instead of 130,000 separate blocks
def build_F_array(mgxs_list, G, mat_id_array, N, h_cell, prompt_factor = 1.):
    """Builds the full fission matrix F for the multi-group diffusion problem.

    Parameters:
    N : int
        Number of cells in one spatial dimension (assumes square grid).
    mat_id_array : np.ndarray
        Array indexing MGXS entries for each spatial cell.
    mgxs_list : list
        List of MGXS data for each cell.
    G : int
        Number of energy groups.
    h_cell : float
        Cell width.
    prompt_factor: float
        The proportion of fission neutrons that are prompt, only used in the transient, otherwise left at default of 1.

    Returns:
    F : scipy.sparse.csr_matrix
        Full fission matrix assembled from the fission blocks.
    """
    RHS_arrays = np.empty((G, G), dtype=object)
    for g in range(G): #receiving group
        for h in range(G):
            RHS_arrays[g, h] = build_fission_group(N, mat_id_array, mgxs_list, g, h, h_cell, prompt_factor)

    F = sps.block_array(RHS_arrays, format='csr')
    return F

#Variables: G, N, max_iters, k_0, tol, A, F
def perform_scaled_power_iteration(A, F, G, N, max_iters=1000, k_0=1.0, tol=1e-6):
    """Performs the scaled power iteration to solve A phi = (1/k) F phi.

    Parameters:
    A : scipy.sparse.csr_matrix
        LHS matrix.
    F : scipy.sparse.csr_matrix
        RHS fission matrix.
    G : int
        Number of energy groups.
    N : int
        Number of cells in one spatial dimension (assumes square grid).
    max_iters : int, optional
        Maximum number of iterations (default is 1000).
    k_0 : float, optional
        Initial guess for the eigenvalue (default is 1.0).
    tol : float, optional
        Convergence tolerance (default is 1e-6).

    Returns:
    k : float
        Converged eigenvalue.
    phi : np.ndarray
        Converged flux vector.
    it : int
        Number of iterations performed.
    """
    phi = np.random.rand(G*N*N)
    phi /= np.linalg.norm(phi)
    k = k_0 #Initial guess for the eigenvalue
    max_iters = max_iters
    tol = tol

    for it in range(max_iters):
        k_old = k
        phi_new = spla.spsolve(A, F @ phi)
        k = np.linalg.norm(phi_new)
        phi_new /= k
        flux_err = np.linalg.norm(phi_new - phi)
        phi = phi_new
        #print(f"iter {it}: k = {k:.8f}, flux change = {flux_err:.3e}")
        if flux_err < tol and abs(k - k_old) < tol:
            #print(f"Converged eigenvalue: {k}")
            #print(f"Converged flux: {phi}")
            #print(f"Converged after {it+1} iterations")
            break
        else:
            if it == max_iters - 1:
                print(f"Did not converge after {max_iters} iterations")
                print(f"Last eigenvalue: {k}")
                print(f"Last flux: {phi}")
                break
    return k, phi, it+1
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from materials.mgxs_data.mgxs_reader import *
from solvers.solver_setups import create_column_major_cell_indices, harmonic_averager, harmonic_averages_to_sparse_entries
from meshing.property_application import create_thermoprop_dense_matrices

#TODO add function to build Vinv the diag(inverse-velocity)
#TODO add function to build C0
#TODO add function to build lambda*chi_d*C
#TODO add function to build RHS from F, A, phi, sum(lambda*chi_d*C)
#TODO #6 preload xs data to a cache so every interpolation does not require reading from h5 files
def xs_interp(temp, ppm, gen_temps = np.array([294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800, 1000, 1200]), gen_ppms = np.array([17000, 17500, 18000]), no_water = True):
    """Parameters:
        temp: the temperature to query at
        ppm: the ppm to query at
        gen_temps: array or list of temperatures that xs data was generated at
        gen_ppms: array or list of boron ppms that xs data was generated at
        no_water: whether to include water xs or not, no water by default. Note: if this is set to true instead of unpacking index [0] will be required"""
    temp_cond = temp in gen_temps #specified here because will be reused
    ppm_cond = ppm in gen_ppms

    to_return = []
    if temp_cond and ppm_cond:#case 1 perfect match
        to_return.extend(mgxs_cont(int(temp), ppm, no_water=no_water))
        return to_return
    
    elif temp_cond ^ ppm_cond: #case 2 single mismatch
        if ((temp > np.max(gen_temps)) or (temp < np.min(gen_temps))) or ((ppm>np.max(gen_ppms)) or (ppm<np.min(gen_ppms))):
            raise ValueError(f'given temp: {temp} or ppm: {ppm} not bounded by gen_temps: [{np.min(gen_temps), np.max(gen_temps)}] or gen_ppms: [{np.min(gen_ppms), np.max(gen_ppms)}]')
        #seperate function here because the xs are stored in a list so they will 'need' to be passed individually
        interp = lambda query, high, low, high_xs, low_xs: low_xs + (((query-low)*(high_xs-low_xs))/(high-low)) #basic linear interpolation here should work with scipy sparses aswell
        if not temp_cond: #since this is xor no need to check the other condition at the same time
            close_temps = gen_temps[np.argsort(np.abs(gen_temps-temp))[0:2]] #finds two closest temps by using argsort to find the closest indices
            hot = np.max(close_temps)
            cold = np.min(close_temps)
            if no_water:                                                                                               
                fuel_hotter_xs = mgxs_cont(hot, ppm, no_water=no_water)[0] #indexed here since no unpacking has occurred
                fuel_colder_xs = mgxs_cont(cold, ppm, no_water=no_water)[0]
            else:
                water_hotter_xs, fuel_hotter_xs = mgxs_cont(hot, ppm)
                water_colder_xs, fuel_colder_xs = mgxs_cont(cold, ppm)
                water_interp_xs = [interp(temp, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(water_hotter_xs, water_colder_xs)]
                to_return.append(water_interp_xs)
            fuel_interp_xs = [interp(temp, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(fuel_hotter_xs, fuel_colder_xs)]
            to_return.append(fuel_interp_xs)
            return to_return
            
        elif not ppm_cond: # second since this is less likely to be the case
            close_ppms = gen_ppms[np.argsort(np.abs(gen_ppms-ppm))[0:2]]
            hot = np.max(close_ppms)    #copy and paste so variable names stay same                                                                                            
            cold = np.min(close_ppms)
            if no_water:                                                                                               
                fuel_hotter_xs = mgxs_cont(temp, hot, no_water=no_water)[0] 
                fuel_colder_xs = mgxs_cont(temp, cold, no_water=no_water)[0]
            else:
                water_hotter_xs, fuel_hotter_xs = mgxs_cont(temp, hot)                                                               
                water_colder_xs, fuel_colder_xs = mgxs_cont(temp, cold)                                                              
                water_interp_xs = [interp(ppm, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(water_hotter_xs, water_colder_xs)]
                to_return.append(water_interp_xs)
            
            fuel_interp_xs = [interp(ppm, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(fuel_hotter_xs, fuel_colder_xs)]
            to_return.append(fuel_interp_xs)   
            return to_return            

    elif (not temp_cond) and (not ppm_cond): #case 3 double mismatch
        if ((temp > np.max(gen_temps)) or (temp < np.min(gen_temps))) or ((ppm>np.max(gen_ppms)) or (ppm<np.min(gen_ppms))):
            raise ValueError(f'given temp: {temp} or ppm: {ppm} not bounded by gen_temps: [{np.min(gen_temps), np.max(gen_temps)}] or gen_ppms: [{np.min(gen_ppms), np.max(gen_ppms)}]')
        #need to do 2D interpolation
        def bilinear_interp(temp_give, temp_1, temp_2, ppm_give, ppm_1, ppm_2, xs_11, xs_12, xs_21, xs_22):
            """_1 is the lower value _2 is the higher value xs_ab = xs @ temp_a, ppm_b"""
            R1 = ((temp_2-temp_give)/(temp_2-temp_1))*xs_11 + ((temp_give-temp_1)/(temp_2-temp_1))*xs_21
            R2 = ((temp_2-temp_give)/(temp_2-temp_1))*xs_12 + ((temp_give-temp_1)/(temp_2-temp_1))*xs_22
            f = ((ppm_2-ppm_give)/(ppm_2-ppm_1))*R1 + ((ppm_give-ppm_1)/(ppm_2-ppm_1))*R2
            return f
        close_temps = gen_temps[np.argsort(np.abs(gen_temps-temp))[0:2]]
        T_2 = np.max(close_temps)
        T_1 = np.min(close_temps)
        close_ppms = gen_ppms[np.argsort(np.abs(gen_ppms-ppm))[0:2]]
        ppm_2 = np.max(close_ppms) 
        ppm_1 = np.min(close_ppms)
        if no_water:
            fuel_xs_11 = mgxs_cont(T_1, ppm_1, no_water=no_water)[0]
            fuel_xs_12 = mgxs_cont(T_1, ppm_2, no_water=no_water)[0]
            fuel_xs_21 = mgxs_cont(T_2, ppm_1, no_water=no_water)[0]
            fuel_xs_22 = mgxs_cont(T_2, ppm_2, no_water=no_water)[0]
        else:
            water_xs_11, fuel_xs_11 = mgxs_cont(T_1, ppm_1)
            water_xs_12, fuel_xs_12 = mgxs_cont(T_1, ppm_2)
            water_xs_21, fuel_xs_21 = mgxs_cont(T_2, ppm_1)
            water_xs_22, fuel_xs_22 = mgxs_cont(T_2, ppm_2)
            water_interp_xs = [bilinear_interp(temp, T_1, T_2, ppm, ppm_1, ppm_2, xs_11, xs_12, xs_21, xs_22) for xs_11, xs_12, xs_21, xs_22 in zip(water_xs_11,water_xs_12,water_xs_21,water_xs_22)]
            to_return.append(water_interp_xs)
        
        fuel_interp_xs = [bilinear_interp(temp, T_1, T_2, ppm, ppm_1, ppm_2, xs_11, xs_12, xs_21, xs_22) for xs_11, xs_12, xs_21, xs_22 in zip(fuel_xs_11,fuel_xs_12,fuel_xs_21,fuel_xs_22)]
        to_return.append(fuel_interp_xs)
        return to_return

def update_xs_by_temperature(
    temperatures_1D: np.ndarray,
    ppm: float,
    fuel_mask: np.ndarray,
) -> list:
    """Interpolate fuel cross sections and preserve the full temperature ordering.

    The returned list is ordered as scattering, absorption, total, diffusion,
    fission, chi, nu-fission, delayed chi, and inverse velocity. Scattering
    contains one sparse matrix per cell and uses None for non-fuel cells. Each
    other entry uses its leading axis for cells and contains NaN for non-fuel
    cells. Decay rates and betas are intentionally excluded.

    Secondary axis has energy from highest (0) to lowest (N-1). ie [0,0] is first cell, highest energy group
    """
    #TODO #7 implement decay rate and betas return during interpolation
    temperatures = np.asarray(temperatures_1D)
    mask = np.asarray(fuel_mask)

    if temperatures.ndim != 1:
        raise ValueError("temperatures_1D must be one-dimensional")
    if mask.ndim != 1:
        raise ValueError("fuel_mask must be one-dimensional")
    if temperatures.shape != mask.shape:
        raise ValueError("temperatures_1D and fuel_mask must have the same length")
    if mask.dtype != np.bool_:
        raise TypeError("fuel_mask must contain booleans")
    if not np.any(mask):
        raise ValueError("fuel_mask must select at least one fuel temperature")
    #TODO #8 implement optional binning (to reduce the number of interpolation calls)

    #Set them in dictionaries first to prevent duplicate interpolation calls first
    unique_fuel_temperatures = list(dict.fromkeys(temperatures[mask].tolist()))
    fuel_xs_by_temperature = {
        temp: xs_interp(temp, ppm, no_water=True)[0]
        for temp in unique_fuel_temperatures
    }

    first_xs = fuel_xs_by_temperature[unique_fuel_temperatures[0]]

    #Setting all entries for scattering matrices, using None for non-fuel cells
    #They all start as None, then fuel cells overwrite None
    scattering = [None] * temperatures.size
    for cell_index in np.flatnonzero(mask):
        temperature = temperatures[cell_index].item()
        scattering[cell_index] = fuel_xs_by_temperature[temperature][0]

    updated_xs = [scattering]
    for xs_index in range(1, 9):
        # The first fuel result gives the expected shape for this cross section.
        # Its leading axis is prepended for one row per input cell below.
        sample = np.asarray(first_xs[xs_index])
        values = np.full(
            (temperatures.size, *sample.shape),
            np.nan,
            dtype=np.result_type(sample.dtype, np.float64),
        )
        for cell_index in np.flatnonzero(mask):
            temperature = temperatures[cell_index].item()
            cell_values = np.asarray(
                fuel_xs_by_temperature[temperature][xs_index]
            )
            # Reject mismatched shapes so an accidental change to the MGXS data
            # cannot silently produce a wrongly shaped solver input.
            if cell_values.shape != sample.shape:
                raise ValueError("interpolated cross sections have inconsistent shapes")
            # Copy this cross section into the row corresponding to the original
            # cell index. Rows outside the fuel mask remain NaN.
            values[cell_index] = cell_values
        updated_xs.append(values)

    return updated_xs
                                                                                                                                                
def build_delayed_fission(N:int, id_array:np.ndarray, mgxs:list, h:int, h_cell:float, beta:float):
    #copied from build_fission_groups with necessary modifications to make it spit out delayed precursors
    #TODO consider changing to use nu-delayed-fission from open-mc instead of the current approximation
    """Builds the fission block f_h = diag_P(beta * (nu*Sigma_f)_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Only the fuel is fissionable, so chi_g is a single scalar and water cells have nu*Sigma_f = 0.
    beta in current iteration should a be a float for only one delayed group. This means this function will be needed to be run for each delayed group seperately"""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
  
    nu_sigma_f_coeffs = np.array([material[6][h] if len(material) > 6 else 0.0 for material in mgxs])
    nu_sigma_f = nu_sigma_f_coeffs[id_array].ravel(order='C')
    block_F = sps.diags(beta*nu_sigma_f*h_cell**2, 0, shape=(N*N, N*N), format='csr')

    return block_F

def build_f_d_array(mgxs_list, G, mat_id_array, N, h_cell, beta):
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
    beta: float
        fraction of delayed neutrons in precursor group.

    Returns:
    f : scipy.sparse.csr_matrix
        delayed nu-fission matrix assembled from the fission blocks.
    """
    RHS_arrays = np.empty((1, G), dtype=object)
    for h in range(G): #no need for little g, should now automatically convert phi with energy dependance into C with only spatial dependance
        RHS_arrays[0, h] = build_delayed_fission(N, mat_id_array, mgxs_list, h, h_cell, beta)

    f = sps.block_array(RHS_arrays, format='csr')
    return f


def build_inverse_velocity(N:int, id_array:np.ndarray, mgxs:list, h:int, h_cell:float):
    #copied from build_fission_groups with necessary modifications to make it spit out vinv for fuel and water
    """Builds the inverse velocity block vinvh = diag_P(vinv_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth."""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
  
    vinv_coeffs = np.array([material[-1][h] for material in mgxs]) #done with [-1] indexing because this way it doesn't require reshuffling the older builders
    vinv = vinv_coeffs[id_array].ravel(order='C')
    block = sps.diags(vinv*h_cell**2, 0, shape=(N*N, N*N), format='csr')

    return block

def build_Vinv_array(mgxs_list, G, mat_id_array, N, h_cell):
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
    beta: float
        fraction of delayed neutrons in precursor group.

    Returns:
    Vinv : scipy.sparse.csr_matrix
        Full fission matrix assembled from the fission blocks.
    """
    #RHS_arrays = np.empty((G, G), dtype=object)
    #for h in range(G):
    #    RHS_arrays[h, h] = build_inverse_velocity(N, mat_id_array, mgxs_list, h, h_cell)
    #Vinv = sps.block_array(RHS_arrays, format='csr')
    #TODO commented above is the original, which leaves off diagonals unitialized since they aren't filled with zeros, below is an AI rewrite to fix this problem 
    
    diagonal_blocks = [build_inverse_velocity(N, mat_id_array, mgxs_list, h, h_cell) for h in range(G)]
    Vinv = sps.block_diag(diagonal_blocks, format ='csr')
    
    return Vinv

def C_prod(f_d, phi:np.ndarray, N:int, E_centers:np.ndarray): #C produced from fission, if used for equilibrium C can be called directly but will result in lambda being baked in
    #TODO not needed due to changes simplifying the f_d@phi operation, remove when finalized
    G = len(E_centers)
    C = f_d@phi
    return C


def build_lam_chi_C(id_array:np.ndarray, mgxs:list, h_cell:float, C:np.ndarray, i_d:int, lam:float): 
    """Builds the lamda*X*C block (lamda*X*C)_gh = diag_P(lambda*(chi_g * C),P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Only accepts the information for ONE delayed precursor group"""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
    chi_coeffs = np.array([material[7][i_d][:] if len(material) > 5 else 0.0 for material in mgxs])
    chi = chi_coeffs[id_array].ravel(order='C')
    chiC = (C@chi.T).ravel(order='C') #creates a N**2 x G matrix then ravels it to a single N**2 * G length vector
    
    return lam*chiC*h_cell**2


def fission_heat(phi, fuel_fission_xs, fuel_mask, energy_per_fission, h_cell):
    """Scale group-major flux to the fuel-average heat rate; return flux and W/cm^3."""
    fuel_mask = np.asarray(fuel_mask, dtype=bool).ravel()
    fission_xs = np.asarray(fuel_fission_xs)  # (cells, groups)
    num_cells, num_groups = fission_xs.shape

    flux_by_cell = np.asarray(phi).reshape(num_groups, num_cells).T
    heat_density = energy_per_fission * np.sum(
        fission_xs * flux_by_cell, axis=1
    )
    heat_density = np.where(fuel_mask, heat_density, 0.0)

    return np.asarray(phi), heat_density


def temp_solver(phi, fission_xs, rod_mask, mat_id_array, N_cells, h_cell, energy_per_fission = 200e6 * 1.60218e-19, T_BOUNDARY=300.0):

    k_grid, inner_k, west_k, east_k, north_k, south_k = create_column_major_cell_indices(mat_id_array)                                            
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


    thermo_props = create_thermoprop_dense_matrices(mat_id_array, ["density", "specific_heat", "thermal_conductivity"], "materials/thermophysical.yaml")
    k_conductivity = thermo_props[2]
    k_x_faces, k_y_faces = harmonic_averager(k_conductivity)
    a_Central, a_West, a_East, a_North, a_South = harmonic_averages_to_sparse_entries(k_x_faces, k_y_faces)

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
              
    phi, heat_gen_map = fission_heat(                                          
        phi, fission_xs, rod_mask, energy_per_fission, h_cell             
    )                                                             


    # A 2D cross section gives power per unit axial length; h_cell is in cm.             
    linear_power = np.sum(heat_gen_map) * h_cell**2                                      
    # 4. Temperature solve                                                               
    b_temperature = np.zeros(N_cells)                                                    
    generation = heat_gen_map.ravel(order='C') * h_cell**2 # W/cm^3 -> W/cm              
    b_temperature[rod_inner_k] = generation[rod_inner_k]                                 
    b_temperature[fixed_k] = T_BOUNDARY                                                  
    T_new = temperature_solver.solve(b_temperature).reshape(mat_id_array.shape)          
                  
    return T_new   
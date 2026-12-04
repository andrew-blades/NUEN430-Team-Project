import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from materials.mgxs_data.mgxs_reader import *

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

    Secondary axis has energy from highst (0) to lowest (N-1). ie [0,0] is first cell, highest energy group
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
                                                                                                                                                
def build_delayed_fission_experimental(N:int, id_array:np.ndarray, mgxs:list, g:int, h:int, h_cell:float, beta:np.ndarray):
    #TODO likely delete this function                     
    #copied from build_fission_groups with necessary modifications to make it spit out delayed precursors                                       
    #TODO consider changing to use nu-delayed-fission from open-mc instead of the current approximation
    """Builds the fission block F_gh = diag_P(beta * (nu*Sigma_f)_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Only the fuel is fissionable, so chi_g is a single scalar and water cells have nu*Sigma_f = 0.
    beta in current iteration should a be a vector (no energy groups splitting)
    experimental because I don't know how the 2d passed to diags will work"""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0
    nu_sigma_f_coeffs = np.array([material[6][h] if len(material) > 6 else 0.0 for material in mgxs])
    nu_sigma_f = nu_sigma_f_coeffs[id_array].ravel(order='C')

    #should return a matrix of shape n_d, n_g
    #block_F = sps.csr_array(beta@(nu_sigma_f*h_cell**2).T)
    #TODO will diagonals still work now that fission is a 2d not a vector? My suspicion is no
    block_F = sps.diags(beta@(nu_sigma_f*h_cell**2).T, 0, shape=(N*N, N*N), format='csr')

    return block_F

def build_delayed_fission(N:int, isoTs:np.ndarray, isoT_inds:np.ndarray, mgxs:list, g:int, h:int, h_cell:float, beta:float):
    #copied from build_fission_groups with necessary modifications to make it spit out delayed precursors
    #TODO consider changing to use nu-delayed-fission from open-mc instead of the current approximation
    """Builds the fission block F_gh = diag_P(beta * (nu*Sigma_f)_h,P * V_P), where V_P = h_cell**2 is the cell volume per unit depth.
    Only the fuel is fissionable, so chi_g is a single scalar and water cells have nu*Sigma_f = 0.
    beta in current iteration should a be a float for only one delayed group. This means this function will be needed to be run for each delayed group seperately"""
    #(nu*sigma_f)_h as a vector over all cells: only materials that have fission data (index 6 in the list, fuel only) contribute, others are 0

    #needs to index for temperature now
    
    #idea of this loop is to fill the isotherms 1 by 1 and add them together (overlay the arrays) which should create the correct temperature and spatially dependant 
    block_F = sps.csr_array(shape=(N*N, N*N))
    for i in range(len(isoTs)):
        nu_sigma_f_coeffs = np.array([mgxs[i][6][h]])
        nu_sigma_f = nu_sigma_f_coeffs[isoT_inds[i]].ravel(order='C')
        block_F += sps.diags(beta*nu_sigma_f*h_cell**2, 0, shape=(N*N, N*N), format='csr')
    
    return block_F

def build_f_d_array(N, isoTs, isoT_inds, mgxs_list, G, h_cell, beta):
    #copied from build_F_array changed only to accept the new build_delayed_fission
    #TODO current thought is to pass the temperatures in place of or in addition to the mat_id_array and use that to call the needed cross section within build_delayed_fission  
    """Builds the delayed fission matrix f for the multi-group diffusion-time problem.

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
    f : scipy.sparse.csr_matrix
        delayed fission matrix assembled from the fission blocks.
    """
    RHS_arrays = np.empty((G, G), dtype=object)
    for g in range(G): #receiving group
        for h in range(G):
            RHS_arrays[g, h] = build_delayed_fission(N, isoTs, isoT_inds, mgxs_list, g, h, h_cell, beta)

    #TODO does this need modification to accept the 2D array?
    f = sps.block_array(RHS_arrays, format='csr')
    return f

def sparse_visualizer(sparse_array):
    #TODO testing use only, remove from final version
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 6))
    plt.spy(sparse_array, markersize=2)
    plt.title("Sparsity Pattern")
    plt.show()
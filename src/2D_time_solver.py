#%%
import numpy as np
import scipy as sp
import scipy.sparse as sps
import cupy as cp
import cupyx.scipy.sparse as cps
import cupyx.scipy.sparse.linalg as cpla
from solvers.diffusion_setups import *
import coupled_eigensolver as ce #currently runs entire file will need to functionalize ce file to stop this
from solvers.time_setups import *
from solvers.heat_generation import get_isotherm

from materials.mgxs_data.mgxs_reader import *
#%%
LAMBDAS = np.array([0.0124,0.0305,0.111,0.301,1.14,3.01]) #1->6 precursor groups
BETAS = np.array([0.00021,0.00140,0.00126,0.00252,0.00074,0.00027]) #1->6 precursor groups
P = 1 - np.sum(BETAS)
bin_acc = 0.4 #Testing in coupled_eigensolver shows this gives the best balance between lookup speed and convergence speed
E_edges = mgxs_cont(300, 17500, give_energies=True)[1]

#%%
def build_lam_chi_C_array(mgxs_list, G, mgxs_index_array, N, h_cell, C_g, p_num, lam):
    # assert np.shape(lam) == np.shape(np.array([0, 6]))
    chi_d_cell = np.empty(len(mgxs_list))
    for i, cell in enumerate(mgxs_list):
        chi_d_cell[i] = cell[7][p_num]

    # total neutron contribution from each cell (before splitting into energy groups) for a given precursor group
    total_neutron_contribution = C_g * lam # lam should be float, so this is element-wise multiplication with C_g
    # multiply by chi_d for each cell to get the contribution in each energy group
    energy_group_contributions = total_neutron_contribution[:, None] * chi_d_cell


    
    return energy_group_contributions.T.ravel(order="C") #To match (G, N^2 format)

#%%

def time_elements_forward(N:int, mgxs_list:list, mgxs_index_array:np.ndarray, phi:np.ndarray, C:list, k:float = 1): #k should only be used on the initial call to divide that first F by k
        F = build_F_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, prompt_factor=P)/k #divide by k to get the initial state corrected since it will likely never be k=1 exactly (proper way is to divide the nu by k but that is integrated with fission) using total fission as prompt fission

        A = sps.block_array(build_LHS_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell)) #same idea as constructing from coupled_eigensolver but again accounting for differing temperatures

        #function to build the lamda x chi_d x C array which should have shape == phi.shape, C0 is a list with 6 elements (1 for each delayed group) and each element has shape phi.shape/N_g, 
        # plan is to have it use chi_d and C to build the 2D version and then ravel it out to a vector
        lXC = [build_lam_chi_C_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, Ci, precursor_group_num, lam) for precursor_group_num, (Ci, lam) in enumerate(zip(C, LAMBDAS))]

        lXC_sum = np.zeros_like(C[0], dtype = 'float64')
        for i in range(len(C)): #this loop can be replaced with lXC_sum lXC[0] + lXC[1] + lXC[2] + ....since the 
            lXC_sum += lXC[i]

        #since this will be built using phi_last and C_last this will act like a source aka the RHS of the entire equation
        pseudo_source = (F-A)@phi + lXC_sum

        #Vinv is now here since there is no reason to keep it seperate as that would require more mgxs calls
        Vinv = build_Vinv_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell)
        return pseudo_source, Vinv

def time_loop_forward(ppm1, duration = 300, dt = 1, mat_id_array = ce.mat_id_array, water_temperature=300):
    """duration and dt (timestep) are both in seconds, duration must be an integer multiple of dt"""
    N = ce.N
    #when saving temperatures use T_map = sps.csr_array(T-300.0) #done so that water, which is all the same temperature, is not stored saving significant space
    ppm0=ce.BORON_PPM
    phi0 = ce.phi
    temperature_2D = ce.temperature_2D


    
    temperature_1D = temperature_2D.ravel(order='C')
    mgxs_list = ce.mgxs_interpolator.update_xs_by_temperature(
        temperature_1D,
        ppm0,
        ce.rod_mask_flattened,
        water_temperature = water_temperature,
        binning_tolerance = bin_acc 
    )
    G = len(mgxs_list[0][1])
    fission_xs = np.array([
        cell_xs[4] if len(cell_xs) > 4 else np.zeros(G)
        for cell_xs in mgxs_list
    ])
    mgxs_index_array = np.arange(N * N).reshape(ce.mat_id_array.shape)



    f_d0 = [build_f_d_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, beta = B) for B in BETAS]

    C0 = [C_prod(f_d, phi0, N, G)/lam for f_d, lam in zip(f_d0, LAMBDAS)] #lambda not built in because it was divided out, needs to be readded later
    RHS0, Vinv0 = time_elements_forward(N=N ,mgxs_list = mgxs_list, mgxs_index_array=mgxs_index_array, phi=phi0, C=C0, k=ce.k)   
    #inverse-velocities are stored with fuel currently in position 9, water assumed to reuse the fuel values can be changed if this proves too difficult
    
    #update xs for new ppm                  
    mgxs_list = ce.mgxs_interpolator.update_xs_by_temperature(temperature_1D, ppm1, ce.rod_mask_flattened, water_temperature = water_temperature, binning_tolerance = bin_acc)                                                                 
    mgxs_index_array = np.arange(N * N).reshape(ce.mat_id_array.shape)

    for t in range(int(duration/dt)):
        dphi:sps.csr_array = spla.solve(Vinv0, RHS0) * dt #A*deltat maybe? 


        #TODO updated here; alternatively can have this as [1] just change arguments in later functions. This is more confusing but I think it should work like this because there is no need (by the solver) to keep the new and old values seperate
        #just need to be careful about the order
        phi1 = (phi0 + dphi).toarray() #dphi should have the same shape as phi so there should be no problems here

        temperature_2D = temp_solver(phi1, fission_xs, ce.rod_mask, ce.mat_id_array, N, ce.h_cell)[0] #TODO update to temperature uses the new flux but the old fission_xs, feels wrong but couldn't be any other way, I think?
        temperature_1D = temperature_2D.ravel(order='C')

        mgxs_list = ce.mgxs_interpolator.update_xs_by_temperature(temperature_1D, ppm1, ce.rod_mask_flattened, water_temperature = water_temperature, binning_tolerance = bin_acc)
        fission_xs = np.array([cell_xs[4] if len(cell_xs) > 4 else np.zeros(G) for cell_xs in mgxs_list])
        mgxs_index_array = np.arange(N * N).reshape(ce.mat_id_array.shape)


        f_d0 = [build_f_d_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, beta = B) for B in BETAS]

        dC = [(C_prod(f_d, phi1, N, G) - lam*C)*dt for f_d, C, lam in zip(f_d0, C0, LAMBDAS)] #FIXME should this be phi be ahead? if using phi0 then this just becomes 0. Currently thinking that it (and f_d) should because it is the new flux producing precursors.
        C0 = [Ci + dCi for Ci,dCi in zip(C0,dC)]

        #update values / make new values old
        RHS0, Vinv0 = time_elements_forward(N=N, mgxs_list = mgxs_list, mgxs_index_array=mgxs_index_array, phi=phi1, C=C0)   

        k_eff = np.trapezoid(phi1.reshape(N**2, G),E_edges[1:],axis=0)/np.trapezoid(phi0.reshape(N**2, G),E_edges[1:],axis=0) #dividing flux spectra integrals to get k_eff TODO determine energy edge selection

        phi0 = np.copy(phi1)

    return FloatingPointError #not sure what to return right now
 

# if __name__ == "__main__":
#     time_loop(ppm1=ce.BORON_PPM, duration=1, dt=1)

# %%
#backwards euler rewrite
def xs_operator(N:int, mgxs_list:list, mgxs_index_array:np.ndarray, dt:float, k:float = 1): #TODO should k always be called just the same initial k or only on the very first state?
        #all xs should be the new xs

        F = build_F_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, prompt_factor=P)/k #divide by k to get the initial state corrected since it will likely never be k=1 exactly (proper way is to divide the nu by k but that is integrated with fission) using total fission as prompt fission

        A = sps.block_array(build_LHS_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell)) #same idea as constructing from coupled_eigensolver but again accounting for differing temperatures

        Vinv = build_Vinv_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell)

        M = (Vinv/dt) - (F-A)
        return M

def pseudo_source(N:int, mgxs_list:list, mgxs_index_array:np.ndarray, phi:np.ndarray, C:list, dt:float, ):
        #function to build the lamda x chi_d x C array which should have shape == phi.shape, C0 is a list with 6 elements (1 for each delayed group) and each element has shape phi.shape/N_g, 
        # plan is to have it use chi_d and C to build the 2D version and then ravel it out to a vector
        lXC = [build_lam_chi_C_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, Ci, i_d, lam) for i_d, (Ci, lam) in enumerate(zip(C, LAMBDAS))]

        lXC_sum = np.zeros_like(C[0], dtype = 'float64')
        for i in range(len(C)): #this loop can be replaced with lXC_sum lXC[0] + lXC[1] + lXC[2] + ....since the 
            lXC_sum += lXC[i]

        #Vinv is now here since there is no reason to keep it seperate as that would require more mgxs calls
        Vinv = build_Vinv_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell)

        
        RHS = (Vinv/dt) - lXC_sum@phi #no unknowns
        return RHS

def time_loop(ppm1, duration = 60, dt = 1, mat_id_array = ce.mat_id_array, water_temperature=300, MAX_PICARD_ITERS = 7, PHI_TOL = 1e-3, C_TOL = 1e-3):
    """duration and dt (timestep) are both in seconds, duration must be an integer multiple of dt"""
    N = ce.N
    #when saving temperatures use T_map = sps.csr_array(T-300.0) #done so that water, which is all the same temperature, is not stored saving significant space
    ppm0=ce.BORON_PPM
    phi0 = ce.phi
    temperature_2D = ce.temperature_2D


    
    temperature_1D = temperature_2D.ravel(order='C')
    mgxs_list = ce.mgxs_interpolator.update_xs_by_temperature(
        temperature_1D,
        ppm0,
        ce.rod_mask_flattened,
        water_temperature = water_temperature,
        binning_tolerance = bin_acc 
    )
    G = len(mgxs_list[0][1])
    fission_xs = np.array([
        cell_xs[4] if len(cell_xs) > 4 else np.zeros(G)
        for cell_xs in mgxs_list
    ])
    mgxs_index_array = np.arange(N * N).reshape(ce.mat_id_array.shape)


    f_d0 = [build_f_d_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, beta = B) for B in BETAS]

    C0 = [C_prod(f_d, phi0, N, G)/lam for f_d, lam in zip(f_d0, LAMBDAS)] #lambda not built in because it was divided out, needs to be readded later  
    #inverse-velocities are stored with fuel currently in position 9, water assumed to reuse the fuel values can be changed if this proves too difficult
    
    #update xs for new ppm                  
    mgxs_list = ce.mgxs_interpolator.update_xs_by_temperature(temperature_1D, ppm1, ce.rod_mask_flattened, water_temperature = water_temperature, binning_tolerance = bin_acc)                                                                 
    mgxs_index_array = np.arange(N * N).reshape(ce.mat_id_array.shape)

    M = xs_operator(N=N ,mgxs_list = mgxs_list, mgxs_index_array=mgxs_index_array, dt = dt, k=ce.k) 
    RHS = pseudo_source(N=N ,mgxs_list = mgxs_list, mgxs_index_array=mgxs_index_array, phi=phi0, C=C0, dt = dt, k=ce.k) 

    for t in range(int(duration/dt)): #0,1 = time 
        C_old = C0
        phi_old = np.copy(phi0)

        for picard_iter in range(MAX_PICARD_ITERS): #old,new = picard
            phi_new = spla.solve(M,RHS)

            f_d_new = [build_f_d_array(mgxs_list, ce.G, mgxs_index_array, N, ce.h_cell, beta = B) for B in BETAS]

            dC = [(C_prod(f_d, phi_new, N, G) - lam*C)*dt for f_d, C, lam in zip(f_d_new, C0, LAMBDAS)] #FIXME should this be phi be ahead? if using phi0 then this just becomes 0. Currently thinking that it (and f_d) should because it is the new flux producing precursors.
            
            C_new = [
                 Ci + (dCi/(1+lam*dt)) 
                 for Ci,dCi,lam in zip(C0,dC, LAMBDAS)]

            

            phi_change = np.linalg.norm(np.abs(phi_old - phi_new))
            total_C_change = np.linalg.norm(
                np.abs(
                 np.array(
                      [Ci_old - Ci_new for Ci_old, Ci_new in zip(C_old, C_new)]
                      )))
            
            if phi_change <= PHI_TOL and total_C_change <= C_TOL:
                break
            elif picard_iter == (MAX_PICARD_ITERS -1):
                print(f'Picard on time {t*dt} did not converge in {MAX_PICARD_ITERS} iterations\nFinal phi change = {phi_change}\nFinal C change = {total_C_change}')

            #update old picard values
            RHS = pseudo_source(N=N, mgxs_list = mgxs_list, mgxs_index_array=mgxs_index_array, phi=phi_new, C=C_new)
            phi_old = np.copy(phi_new)
            C_old = C_new

        phi1 = np.copy(phi_new)
        C1 = C_new

        temperature_2D = temp_solver(phi1, fission_xs, ce.rod_mask, ce.mat_id_array, N, ce.h_cell)[0] #TODO update to temperature uses the new flux but the old fission_xs, feels wrong but couldn't be any other way, I think?
        temperature_1D = temperature_2D.ravel(order='C')
        mgxs_list = ce.mgxs_interpolator.update_xs_by_temperature(temperature_1D, ppm1, ce.rod_mask_flattened, water_temperature = water_temperature, binning_tolerance = bin_acc)
        fission_xs = np.array([cell_xs[4] if len(cell_xs) > 4 else np.zeros(G) for cell_xs in mgxs_list])
        mgxs_index_array = np.arange(N * N).reshape(ce.mat_id_array.shape)
        M = xs_operator(N=N ,mgxs_list = mgxs_list, mgxs_index_array=mgxs_index_array, dt = dt, k=ce.k) #does not depend on C so it can be updated outside the picard if temeprature stays out of the picard
        RHS = pseudo_source(N=N, mgxs_list = mgxs_list, mgxs_index_array=mgxs_index_array, phi=phi1, C=C1)

        phi0 = np.copy(phi1)
        C0 = C1

        k_eff = np.trapezoid(phi1.reshape(N**2, G),E_edges[1:],axis=0)/np.trapezoid(phi0.reshape(N**2, G),E_edges[1:],axis=0) #dividing flux spectra integrals to get k_eff TODO determine energy edge selection

        
    return FloatingPointError #not sure what to return right now
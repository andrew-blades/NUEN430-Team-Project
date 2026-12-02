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
#initialized seperately because we might want to change this to use openmc data later
LAMBDAS = np.array([0.0124,0.0305,0.111,0.301,1.14,3.01]) #1->6 precursor groups
BETAS = np.array([0.00021,0.00140,0.00126,0.00252,0.00074,0.00027]) #1->6 precursor groups
#%%

def build_pseudo_source(ppm:float, isoTs:np.ndarray, isoT_inds:np.ndarray, fuel_mgxs_list:list, phi:np.nd_array, C:np.nd_array, water_mgxs:list, k = 1): #k should only be used on the initial call to divide that first F by k
        mgxs_list = [water_mgxs, fuel_mgxs_list]

        F = build_F_temp_array(ce.N, isoTs, isoT_inds fuel_mgxs_list, ce.G, ce.h_cell)/k #divide by k to get the initial state corrected since it will likely never be k=1 exactly (proper way is to divide the nu by k but that is integrated with fission) using total fission as prompt fission
        #currently non-existant version of build_F_array that uses the different temperatures instead of/in addition to material index


        A = sps.block_array(build_LHS_temp_array(ce.N, isoTs, isoT_inds, mgxs_list, ce.G, ce.h_cell)) #same idea as constructing from coupled_eigensolver but again accounting for differing temperatures

        #function to build the lamda x chi_d x C array which should have shape == phi.shape, C0 is a list with 6 elements (1 for each delayed group) and each element has shape phi.shape/N_g, 
        # plan is to have it use chi_d and C to build the 2D version and then ravel it out to a vector
        lXC = [build_lam_chi_C_temp_array(ce.N, isoTs, isoT_inds, fuel_mgxs_list, ce.G, ce.h_cell, Ci) for Ci in C] #DNPs not in water so only fuel is needed (might need both just for convinience but not strictly necessary)

        lXC_sum = np.zeros_like(C[0], dtype = 'float64')
        for i in range(len(C)): #this loop can be replaced with lXC_sum lXC[0] + lXC[1] + lXC[2] + ....since the 
            lXC_sum += lXC[i]

        #since this will be built using phi_last and C_last this will act like a source aka the RHS of the entire equation
        pseudo_source = (F-A)@phi + lXC_sum

        return pseudo_source

def time_loop(ppm1, duration = 300, dt = 1, mat_id_array = ce.mat_id_array):
    """duration and dt (timestep) are both in seconds, duration must be an integer multiple of dt"""
    isoT, isoT_ind, T0= get_isotherm(ce.temp_solver(ce.phi, ce.fuel_xs))
    #when saving temperatures use T_map = sps.csr_array(T-300.0) #done so that water, which is all the same temperature, is not stored saving significant space
    ppm0=ce.PPM0
    phi0 = ce.phi

    water_mgxs_list_0 =  xs_interp(300, ppm0, no_water = False)[0] #needed only for the equilibrium state
    fuel_mask = np.where(mat_id_array == 1) #extracts all fuel indices
    fuel_mgxs_list_0 = [xs_interp(Temp, ppm0)[0] for Temp in isoT]


    f_d0 = [build_f_d_temp_array(ce.N, isoT, isoT_ind, fuel_mgxs_list_0, ce.G, ce.h_cell, beta = B) for B in BETAS]

    C0 = [f_d@phi0 for f_d in f_d0] #placeholder until final form is known, need something that calculated C0 or lamda*C0 depending on how the function is done from lambda0*C0 = beta(nu-fission)0*phi0, currently assumed lambda is built in
    RHS0 = build_pseudo_source(ppm=ppm0, isoTs = isoT, isoT_inds = isoT_ind, fuel_mgxs_list = fuel_mgxs_list_0, phi=phi0, C=C0, water_mgxs=water_mgxs_list_0)   
    Vinv0 = Vinv_builder(ppm=ce.PPM0, isoTs = isoT, isoT_inds = isoT_ind, mat_id_array = ce.mat_id_array, vinv_g = fuel_mgxs_list_0[:][9])
    #inverse-velocities are stored with fuel currently in position 9, water assumed to reuse the fuel values can be changed if this proves too difficult
    
    #update xs for new ppm
    water_mgxs_list_1 = xs_interp(300, ppm1, no_water = False)[0] #made since water stays the same temperature, while fuel temperature does have an impact due to flux averaging, the impact is small so using a fixed lookup
    fuel_mgxs_list_0 = [xs_interp(Temp, ppm1)[0] for Temp in np.unique(T0[fuel_mask])]

    for t in range(int(duration/dt)):
        dphi:sps.csr_array = spla.solve(Vinv0, RHS0) * dt


        #TODO updated here can have this as [1] just change arguments in later functions. More confusing but I think it should work like this because there is no need (by the solver) to keep the new and old values seperate
        #just need to be careful about the order
        phi0 = (phi0 + dphi).toarray() #dphi should have the same shape as phi so there should be no problems here
        isoT, isoT_ind, T0 = get_isotherm(ce.temp_solver(phi1, fuel_mgxs_list_0)) #TODO won't natively work, make changes when solver is finalized

        fuel_mgxs_list_0 = [xs_interp(Temp, ppm1)[0] for Temp in isoT]


        f_d0 = [build_f_d_temp_array(ce.N, isoT, isoT_ind, fuel_mgxs_list_0, ce.G, ce.h_cell, beta = B) for B in BETAS]

        dC = [(f_d@phi0 - C)*dt for f_d, C in zip(f_d0,C0)] #FIXME should this be phi be ahead? if using phi0 then this just becomes 0. Currently thinking that it (and f_d) should because it is the new flux producing precursors
        C0 = (C0 + dC)

        #update values / make new values old
        RHS0 = build_pseudo_source(ppm=ppm1, isoTs = isoT, isoT_inds = isoT_ind, fuel_mgxs_list = fuel_mgxs_list_0, phi=phi0, C=C0, water_mgxs=water_mgxs_list_1)   
        Vinv0 = Vinv_builder(ppm=ppm1, isoTs = isoT, isoT_inds = isoT_ind, mat_id_array = ce.mat_id_array, vinv_g = fuel_mgxs_list_0[:][9])

    return FloatingPointError #not sure what to return right now
        

     




# %%

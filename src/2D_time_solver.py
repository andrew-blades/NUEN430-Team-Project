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
def time_loop(ppm1, duration = 300, dt = 1):
    """duration and dt (timestep) are both in seconds, duration must be an integer multiple of dt"""
    T0=ce.temp_solver(ce.phi, ce.fuel_xs)
    #when saving temperatures use Temperature = sps.csr_array(T-300.0) #done so that water, which is all the same temperature, is not stored saving significant space
    ppm0=ce.PPM0
    A0 = ce.A
    F0 = ce.F/ce.k_eff #divide by k to get the initial state corrected since it will likely never be 1. exactly (proper way is to divide the nu by k but that is integrated with fission) using total fission as prompt fission
    f0 = [build_f_d_array(ce.N, ce.mat_id_array, ce.mgxs_list, ce.G, ce.h_cell, b) for b in BETAS ] #massive list
    #C0 = f0/LAMBDAS #FIXME should this be simple element wise division? No I also don't think this can be done with inverse multiplication, need to somehow match the lambdas to the right precursor group
    #C0 = cps.csr_array([build_f_d_array(ce.N, ce.mat_id_array, ce.mgxs_list, ce.G, ce.h_cell, b)/l for b, l in zip(BETAS, LAMBDAS)]) #Should work but is not very efficient, also gigantic being N_g x (N_cells)**2 x N_d in size
    C0 = [(f_d@ce.phi)/l for f_d, l in zip(f0, LAMBDAS)] #now a list, needs f0 to be a list too, still not efficienct I suspect
    V0inv = xs_interp(T0, ppm0, no_water=True)[0][9] #FIXME replace with Vinv builder when completed
    #for t in range(duration/dt):

# %%
T0=ce.temp_solver(ce.phi, ce.fuel_xs)
ce.sparse_heat_map(sps.csr_array(T0-300.0), 'raw')
#%%
aq, wq, T0 = get_isotherm(T0,1e-3)
Temperature = sps.csr_array(T0-300.0)
ce.sparse_heat_map(Temperature, 1e-3)
# %%
aq, wq, T0 = get_isotherm(T0,100)
Temperature = sps.csr_array(T0-300.0)
ce.sparse_heat_map(Temperature, 100)
# %%

#%%
import numpy as np
import scipy as sp
import scipy.sparse as sps
import cupy as cp
import cupyx.scipy.sparse as cps
import cupyx.scipy.sparse.linalg as cpla
from solvers.diffusion_setups import *
import coupled_eigensolver as ce
from solvers.time_setups import *

from materials.mgxs_data.mgxs_reader import *

#%%
#initialized seperately because we might want to change this to use openmc data later
LAMBDAS = cp.array([0.0124,0.0305,0.111,0.301,1.14,3.01]) #1->6 precursor groups
BETAS = cp.array([0.00021,0.00140,0.00126,0.00252,0.00074,0.00027]) #1->6 precursor groups
#%%
def time_loop(T0, ppm0, ppm1, duration = 1200, dt = 1):
    """duration and dt (timestep) are both in seconds, duration must be an integer multiple of dt"""
    A0 = ce.A
    F0 = ce.F/ce.k #divide by k to get the initial state corrected since it will likely never be 1. exactly (proper way is to divide the nu by k but that is integrated with fission) using total fission as prompt fission
    f0 = cps.csr_array([build_f_d_array(ce.N, ce.mat_id_array, ce.mgxs_list, ce.G, ce.h_cell, b) for b in BETAS ]) #maybe should bne a stacker not just an array call
    #C0 = f0/LAMBDAS #FIXME should this be simple element wise division? No I also don't think this can be done with inverse multiplication, need to somehow match the lambdas to the right precursor group
    C0 = cps.csr_array([build_f_d_array(ce.N, ce.mat_id_array, ce.mgxs_list, ce.G, ce.h_cell, b)/l for b, l in zip(BETAS, LAMBDAS)]) #Should work but is not very efficient, also gigantic being N_g x (N_cells)**2 x N_d in size
    V0 = nxs_cont(T0, ppm0)[2]
    for t in range(duration/dt):

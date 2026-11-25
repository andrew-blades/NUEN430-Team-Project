#%%
import numpy as np
import scipy as sp
import scipy.sparse as sps
import cupyx.scipy.sparse as cps
import cupyx.scipy.sparse.linalg as cpla
from solvers.diffusion_setups import *
import coupled_eigensolver as coes

from materials.mgxs_data.mgxs_reader import *

#%%
A0 = coes.A
F0 = coes.F/coes.k #divide by k to get the initial state corrected since it will likely never be 1. exactly (proper way is to divide the nu by k but that is integrated with fission)

import cupyx
import scipy as sp
import numpy as np
import cupy as cp
from meshing.mesh_builder import build_empty_array
import cupyx.scipy.sparse as sps
import cupyx.scipy.sparse.linalg as spla

N = 10
N_GROUPS = 6
LAMBDAS = cp.array([0.0124,0.0305,0.111,0.301,1.14,3.01]) #1->6 precursor groups
BETAS = cp.array([0.00021,0.00140,0.00126,0.00252,0.00074,0.00027]) #1->6 precursor groups
MGT   = 0.00001
I = cupyx.scipy.sparse.identity(N_GROUPS+1, format='csr')

T_end = 100
dt=0.1 #s
times = cp.arange(0, T_end+dt, dt)
time_cpu = np.arange(0, T_end+dt, dt) #Keep this on RAM for for-loop iterations
rho = 0
beta = cp.sum(BETAS)
sol = cp.empty((N_GROUPS+1, len(time_cpu)))


#Initializing A here so cupy doesn't have to keep reallocating it each time make_A_matrix is called
A = cp.empty((N_GROUPS+1, N_GROUPS+1))
def make_A_matrix(change_in_n_placeholder, rho):
    
    A[0,0] = (rho-beta)/MGT
    A[1:,0] = BETAS / MGT
    A[0,1:] = LAMBDAS
    #setting diagonal elements (except first) to be negative lambdas
    idx = cp.arange(1, N_GROUPS+1)
    A[idx, idx] = -LAMBDAS
    return A

def sparse_make_A_matrix(change_in_n_placeholder, rho):
    # 1. A[0,0] = (rho-beta)/MGT
    data_00 = cp.array([(rho - beta) / MGT])
    row_00 = cp.array([0])
    col_00 = cp.array([0])
    
    # 2. A[1:, 0] = BETAS / MGT
    data_col0 = BETAS / MGT
    row_col0 = cp.arange(1, N_GROUPS+1)
    col_col0 = cp.zeros(N_GROUPS, dtype=int)
    
    # 3. A[0, 1:] = LAMBDAS
    data_row0 = LAMBDAS
    row_row0 = cp.zeros(N_GROUPS, dtype=int)
    col_row0 = cp.arange(1, N_GROUPS+1)
    
    # 4. A[idx, idx] = -LAMBDAS
    data_diag = -LAMBDAS
    row_diag = cp.arange(1, N_GROUPS+1)
    col_diag = cp.arange(1, N_GROUPS+1)
    
    # Combine all coordinates and data
    data = cp.concatenate((data_00, data_col0, data_row0, data_diag))
    row = cp.concatenate((row_00, row_col0, row_row0, row_diag))
    col = cp.concatenate((col_00, col_col0, col_row0, col_diag))
    
    # Build the sparse matrix
    A_coo = sps.coo_matrix((data, (row, col)), shape=(N_GROUPS+1, N_GROUPS+1))
    
    # Convert to Compressed Sparse Row (CSR) format for fast arithmetic in the solver
    return A_coo.tocsr()

#Source terms
b_0 = cp.zeros(N_GROUPS+1) #No sources

#Initial conditions for neutron flux and precursor concentrations
phi_0 = cp.empty(N_GROUPS+1)
phi_0[0] = 1.0 #Initial neutron flux
phi_0[1:] = 0.0 #Initial precursor concentrations
sol[:, 0] = phi_0

#Initial conditions are set, now a need for backward Euler time integration
for idx in range(len(time_cpu) - 1):
    Atp1 = sparse_make_A_matrix(change_in_n_placeholder=None, rho=rho)
    rhs = dt*b_0 + sol[:, idx]
    mat =  I - dt * Atp1
    sol[:, idx+1] = spla.spsolve(mat,rhs)

sol_cpu = cp.asnumpy(sol)
from matplotlib import pyplot as plt
#plotting
fig, axes = plt.subplots(2, 3, figsize=(14,6), sharex=True)
axes = axes.ravel()

for i, ax in enumerate(axes, start=1):
    lab = f"C{i}"
    ax.plot(time_cpu, sol_cpu[i, :], label=lab)
    ax.grid(True)
    ax.legend()
    ax.set_ylabel(lab)

for ax in axes[3:]:
    ax.set_xlabel("Time (s)")

plt.suptitle("Point kinetics solution - 6 precursor concentrations")
plt.tight_layout()
plt.show()
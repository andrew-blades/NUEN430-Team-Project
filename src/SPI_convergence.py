#%%
from solvers.diffusion_setups import *
import numpy as np
import matplotlib.pyplot as plt
from solvers.interpolator import MGXSInterpolator
from meshing.mesh_builder import build_single_rod_mesh
from materials.mgxs_data.mgxs_gen import mgxs_gen
#%%
def eigen_convergence(max_eigen_iters = 100, eigen_tol = 1e-5, cached_ref = True, self_ref = False):
    """test single temperature and ppm convergence of the scaled power iteration used for the k-eigenvalue problem, reference value is the OpenMC output
    WARNING: if cached_ref == False then openmc will run"""
    boron_ppm = 17000
    boundary_temperature = 300
    binning_tolerance = 0.8
    N_coarse = np.array([10,20,40,80,160, 320])
    mgxs_interpolator = MGXSInterpolator(
                [294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800, 1000, 1200],
                [10_000, 16000, 16400, 16500, 17000, 17500, 18000, 25000],
            )

    def run_eigensolver(N):
        mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=False)
        rod_mask = mat_id_array == 1
        rod_mask_flattened = rod_mask.ravel(order='C')

        temperature_2D = np.full(mat_id_array.shape, boundary_temperature)
        temperature_1D = temperature_2D.ravel(order='C')

        mgxs_list = mgxs_interpolator.update_xs_by_temperature(
                    temperature_1D,
                    boron_ppm,
                    rod_mask_flattened,
                    water_temperature=boundary_temperature,
                    binning_tolerance=binning_tolerance,
                )
        G = len(mgxs_list[0][1])

        mgxs_index_array = np.arange(N * N).reshape(mat_id_array.shape)
        A = sps.block_array(
            build_LHS_array(mgxs_list, G, mgxs_index_array, N, h_cell),
            format='csr',
        )
        F = build_F_array(mgxs_list, G, mgxs_index_array, N, h_cell)
        k, phi, eigen_iterations = perform_scaled_power_iteration(
            A,
            F,
            G,
            N,
            max_iters=max_eigen_iters,
            k_0=1.0,
            tol=eigen_tol, 
            )
        return k

    if self_ref:
        ref_k = run_eigensolver(np.max(N_coarse)*4)
    elif cached_ref: #incase one doesn't want to run openmc uses the 17000ppm, 300K result
        ref_k = 1.002336424593506
    else:
        #will run openmc
        ref_k = mgxs_gen(energy_edges=[0, 0.025, 1, 10**6, 10**7],fuel_temperature=boundary_temperature, boron_ppm = boron_ppm, to_file=False)

    k_coarse = [run_eigensolver(N) for N in N_coarse]
    errors = np.array([np.abs(ref_k - k) for k in k_coarse])
    return N_coarse, errors
#%%
def plot_convergence(N_coarse, errors):
    print(f'errors = {errors:.4f}\n N_cells = {N_coarse**2}\n')
    for i in range(len(N_coarse) - 1):
        p = np.log(errors[i+1] / errors[i]) / np.log(N_coarse[i+1] / N_coarse[i])
        print(f"Observed order ({N_coarse[i]} -> {N_coarse[i+1]}): p = {p:.3f}")
    N_coarse = N_coarse.astype(np.float64)
    fig,ax = plt.subplots()
    ax.loglog(N_coarse**2, errors, label = 'coarse errors')
    ref_line1 = errors[0] * (N_coarse**2)**-1
    ref_line2 = errors[0] * (N_coarse**2)**-2
    ax.loglog(N_coarse**2, ref_line1, '--', label='O(1/N) [slope -1]')
    ax.loglog(N_coarse**2, ref_line2, ':', label='O(1/N^2) [slope -2]')
    ax.legend()
    ax.set_xlabel('number of cells')
    ax.set_ylabel('error')
    ax.set_title('Refinement study for k-eigensolver')
    ax.grid()

#%%
if __name__ == "__main__":
    Ns, errs = eigen_convergence(self_ref = True)
    plot_convergence(Ns, errs)
# %%

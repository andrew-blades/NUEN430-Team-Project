#%%
from solvers.diffusion_setups import *
import numpy as np
import matplotlib.pyplot as plt
from solvers.interpolator import MGXSInterpolator
from meshing.mesh_builder import build_single_rod_mesh
from materials.mgxs_data.mgxs_gen import mgxs_gen
#%%
def eigen_convergence(max_eigen_iters = 100, eigen_tol = 1e-5, cached_ref = True):
    """test single temperature and ppm convergence of the scaled power iteration used for the k-eigenvalue problem, reference value is the OpenMC output"""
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
    
    if cached_ref: #incase one doesn't want to run openmc uses the 17000ppm, 300K result
        ref_k = 1.002336424593506
    else:
        ref_k = mgxs_gen(energy_edges=[0, 0.025, 1, 10**6, 10**7],fuel_temperature=boundary_temperature, boron_ppm = boron_ppm, to_file=False)
    
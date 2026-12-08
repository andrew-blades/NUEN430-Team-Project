#%%
from solvers.diffusion_setups import *
import numpy as np
import matplotlib.pyplot as plt
from solvers.interpolator import MGXSInterpolator
from meshing.mesh_builder import build_single_rod_mesh
#%%
def eigen_convergence(max_eigen_iters=100, eigen_tol=1e-5):
    """Run a flux convergence study for the scaled power iteration."""
    boron_ppm = 17000
    boundary_temperature = 300
    binning_tolerance = 0.8
    N_coarse = np.array([10,20,40,80,160, 320, 640])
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
        _, phi, _ = perform_scaled_power_iteration(
            A,
            F,
            G,
            N,
            max_iters=max_eigen_iters,
            k_0=1.0,
            tol=eigen_tol, 
            )
        return phi, G

    fluxes = [run_eigensolver(N) for N in N_coarse]
    errors = []
    for i in range(len(N_coarse) - 1):
        coarse_phi, G = fluxes[i]
        fine_phi, _ = fluxes[i + 1]
        refinement_ratio = N_coarse[i + 1] // N_coarse[i]
        restricted_phi = (
            fine_phi.reshape(G, N_coarse[i], refinement_ratio,
                             N_coarse[i], refinement_ratio)
            .mean(axis=(2, 4))
            .ravel()
        )
        coarse_phi = np.asarray(coarse_phi) / np.linalg.norm(coarse_phi)
        restricted_phi /= np.linalg.norm(restricted_phi)
        errors.append(np.linalg.norm(coarse_phi - restricted_phi))

    return N_coarse[:-1], np.asarray(errors)
#%%
def plot_convergence(N_coarse, errors):
    formatted_errors = np.array2string(
        errors,
        formatter={"float_kind": lambda value: f"{value:.4e}"},
    )
    print(f'errors = {formatted_errors}\n N_cells = {N_coarse**2}\n')
    for i in range(len(N_coarse) - 1):
        p = np.log(errors[i] / errors[i+1]) / np.log(N_coarse[i+1] / N_coarse[i])
        print(f"Observed order ({N_coarse[i]} -> {N_coarse[i+1]}): p = {p:.3f}")
    N_coarse = N_coarse.astype(np.float64)
    fig,ax = plt.subplots()
    ax.loglog(N_coarse**2, errors, label='flux L2 errors')
    ref_line1 = errors[0] * (N_coarse**2)**-1
    ref_line2 = errors[0] * (N_coarse**2)**-2
    ax.loglog(N_coarse**2, ref_line1, '--', label='O(1/N) [slope -1]')
    ax.loglog(N_coarse**2, ref_line2, ':', label='O(1/N^2) [slope -2]')
    ax.legend()
    ax.set_xlabel('number of cells')
    ax.set_ylabel('L2 flux error')
    ax.set_title('Flux refinement study for k-eigensolver')
    ax.grid()
    plt.show()

#%%
if __name__ == "__main__":
    Ns, errs = eigen_convergence()
    plot_convergence(Ns, errs)
# %%

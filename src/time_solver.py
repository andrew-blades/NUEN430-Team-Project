#%%
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from solvers.diffusion_setups import *
from coupled_eigensolver import solve_coupled_eigensolver
from solvers.time_setups import *
from solvers.heat_generation import solve_temperature_backward_euler
from solvers.data_lib import Data_Lib
from materials.mgxs_data.mgxs_reader import *
#%%
LAMBDAS = np.array([0.0124,0.0305,0.111,0.301,1.14,3.01]) #1->6 precursor groups
BETAS = np.array([0.00021,0.00140,0.00126,0.00252,0.00074,0.00027]) #1->6 precursor groups
ENERGY_PER_FISSION = 200e6 * 1.60218e-19
bin_acc = 0.4 #Testing in coupled_eigensolver shows this gives the best balance between lookup speed and convergence speed
#%%
def build_lam_chi_C_array(mgxs_list, G, mgxs_index_array, N, h_cell, C_g, p_num, lam):
    chi_d_cell = np.zeros((G, N * N))

    for i, cell in enumerate(mgxs_list):
        if len(cell) > 7:
            chi_d_cell[:, i] = np.asarray(cell[7][p_num])

    C_g = np.asarray(C_g)
    if C_g.size != N * N:
        raise ValueError(f"Unexpected precursor concentration shape: {C_g.shape}")

    energy_group_contributions = chi_d_cell * (lam * C_g)[None, :]
    return energy_group_contributions.ravel(order="C")


def build_prompt_fission_array(
    mgxs_list,
    G,
    mgxs_index_array,
    N,
    h_cell,
    betas=BETAS,
):
    """Build the prompt fission operator from OpenMC's total chi."""
    betas = np.asarray(betas, dtype=float)
    prompt_mgxs_list = []

    for cell in mgxs_list:
        prompt_cell = list(cell)
        if len(cell) > 7:
            delayed_chi = np.asarray(cell[7], dtype=float)
            expected_shape = (betas.size, G)
            if delayed_chi.shape != expected_shape:
                raise ValueError(
                    "Unexpected delayed chi shape: "
                    f"{delayed_chi.shape}, expected {expected_shape}"
                )
            prompt_cell[5] = (
                np.asarray(cell[5], dtype=float)
                - np.einsum("i,ig->g", betas, delayed_chi)
            )
        prompt_mgxs_list.append(prompt_cell)

    return build_F_array(
        prompt_mgxs_list,
        G,
        mgxs_index_array,
        N,
        h_cell,
    )


#backwards euler rewrite
def xs_operator(N:int, mgxs_list:list, mgxs_index_array:np.ndarray, dt:float, k:float, G:int, h_cell:float):
        #all xs should be the new xs

        F = build_prompt_fission_array(
            mgxs_list,
            G,
            mgxs_index_array,
            N,
            h_cell,
        ) / k

        A = sps.block_array(build_LHS_array(mgxs_list, G, mgxs_index_array, N, h_cell)) #same idea as constructing from coupled_eigensolver but again accounting for differing temperatures

        Vinv = build_Vinv_array(mgxs_list, G, mgxs_index_array, N, h_cell)

        M = (Vinv/dt) - (F-A)
        return M


def total_reactor_power(phi, fission_xs, fuel_mask, h_cell):
    fission_xs = np.asarray(fission_xs, dtype=float)
    flux_by_cell = np.asarray(phi, dtype=float).reshape(
        fission_xs.shape[1],
        fission_xs.shape[0],
    ).T
    heat_density = ENERGY_PER_FISSION * np.sum(
        fission_xs * flux_by_cell,
        axis=1,
    )
    heat_density = np.where(
        np.asarray(fuel_mask, dtype=bool).ravel(order='C'),
        heat_density,
        0.0,
    )
    return float(np.sum(heat_density) * h_cell**2)


def backward_RHS(N:int, mgxs_list:list, mgxs_index_array:np.ndarray, phi:np.ndarray, C:np.ndarray, dt:float, G:int, h_cell:float):
        #phi should be phi0 (old time, no picard) and C should be C_old (old picard but new time)
        #function to build the lamda x chi_d x C array which should have shape == phi.shape, C is a list with 6 elements (1 for each delayed group) and each element has shape phi.shape/N_g, 
        # plan is to have it use chi_d and C to build the 2D version and then ravel it out to a vector
        lXC = [build_lam_chi_C_array(mgxs_list, G, mgxs_index_array, N, h_cell, C[i_d], i_d, lam) for i_d, lam in enumerate(LAMBDAS)]

        lXC_sum = np.zeros_like(lXC[0], dtype='float64')
        for delayed_source in lXC:
            lXC_sum += delayed_source

        #Vinv is now here since there is no reason to keep it seperate as that would require more mgxs calls
        Vinv = build_Vinv_array(mgxs_list, G, mgxs_index_array, N, h_cell)

        
        RHS = (Vinv/dt)@phi + lXC_sum #no unknowns
        return RHS

def time_loop(
    ppm1,
    duration=60,
    dt=1,
    mat_id_array=None,
    water_temperature=300,
    MAX_PICARD_ITERS=7,
    PHI_TOL=1e-3,
    C_TOL=1e-3,
    T_TOL=1,
    N=100,
    h_cell=None,
    eigen_state=None,
    disable_stability_error=False
):
    """duration and dt (timestep) are both in seconds, duration must be an integer multiple of dt"""
    if dt <= 0:
        raise ValueError("dt must be positive")
    if duration < 0:
        raise ValueError("duration cannot be negative")
    num_steps = int(round(duration / dt))
    if not np.isclose(num_steps * dt, duration):
        raise ValueError("duration must be an integer multiple of dt")
    
    inf_flux_error = False
    pos_flux_error = False

    if eigen_state is None:
        eigen_state = solve_coupled_eigensolver(
            N=N,
            mat_id_array=mat_id_array,
            h_cell=h_cell,
            boron_ppm=17_000,
            boundary_temperature=300.0,
            volumetric_heat_w_cm3=30.0,
            temperature_tol=T_TOL
        )
    elif not isinstance(eigen_state, dict):
        raise TypeError("eigen_state must be a dictionary returned by solve_coupled_eigensolver")

    required_state = (
        "N",
        "G",
        "mat_id_array",
        "h_cell",
        "rod_mask",
        "rod_mask_flattened",
        "temperature_2D",
        "phi",
        "k",
        "mgxs_interpolator",
        "boron_ppm",
        "boundary_temperature",
    )
    missing_state = [key for key in required_state if key not in eigen_state]
    if missing_state:
        raise KeyError(f"eigen_state is missing required keys: {missing_state}")

    N = eigen_state["N"]
    G = eigen_state["G"]
    h_cell = eigen_state["h_cell"] if h_cell is None else h_cell
    if mat_id_array is None:
        mat_id_array = eigen_state["mat_id_array"]
    else:
        mat_id_array = np.asarray(mat_id_array)
        if mat_id_array.shape != (N, N):
            raise ValueError(f"mat_id_array must have shape ({N}, {N})")

    rod_mask = mat_id_array == 1
    rod_mask_flattened = rod_mask.ravel(order='C')
    mgxs_interpolator = eigen_state["mgxs_interpolator"]
    #when saving temperatures use T_map = sps.csr_array(T-300.0) #done so that water, which is all the same temperature, is not stored saving significant space
    ppm0 = eigen_state["boron_ppm"]
    boundary_temperature = eigen_state["boundary_temperature"]

    data = Data_Lib(
        energy_edges=mgxs_cont(int(boundary_temperature), int(ppm0), give_energies=True, no_water=True)[1],
        betas = BETAS,
        lambdas=LAMBDAS,
        PPM0=ppm0,
        PPM1=ppm1,
        duration=duration,
        dt=dt
        )
    
    temperature_2D_0 = np.copy(eigen_state["temperature_2D"])
    if temperature_2D_0.shape != mat_id_array.shape:
        raise ValueError("eigen_state temperature_2D shape must match mat_id_array")
    temperature_1D = temperature_2D_0.ravel(order='C')
    mgxs_list = mgxs_interpolator.update_xs_by_temperature(
        temperature_1D,
        ppm0,
        rod_mask_flattened,
        water_temperature = water_temperature,
        binning_tolerance = bin_acc 
    )
    G = len(mgxs_list[0][1])
    mgxs_index_array = np.arange(N * N).reshape(mat_id_array.shape)

    initial_fission_xs = np.array([
        cell_xs[4] if len(cell_xs) > 4 else np.zeros(G)
        for cell_xs in mgxs_list
    ])

    f_d0 = [build_f_d_array(mgxs_list, G, mgxs_index_array, N, h_cell, beta = B) for B in BETAS]
    k0 = eigen_state["k"]
    phi0 = np.copy(eigen_state["phi"])
    C0 = np.stack([
        (f_d @ phi0) / (k0 * lam)
        for f_d, lam in zip(f_d0, LAMBDAS)
    ])
        
    power_history = np.array([
        total_reactor_power(
            phi0,
            initial_fission_xs,
            rod_mask,
            h_cell,
        )
    ])

    data.add_phi_and_C(phi0, C0) #################################################################################################
    data.add_temperature_map(temperature_2D_0, sparse=True) #####################################################################
    data.add_max_temp_xs(mgxs_list)##################################################################################################
    max_temp_history = [np.max(temperature_2D_0)]
    for t in range(num_steps): #subscripts 0 & 1 = time
        print(f't={t*dt}')
        C_old = np.copy(C0)
        phi_old = np.copy(phi0)
        T_2D_old = np.copy(temperature_2D_0)

        picard_converged = False
        for picard_iter in range(MAX_PICARD_ITERS): #subscripts old & new = picard
            temperature_1D = T_2D_old.ravel(order='C')
            mgxs_list = mgxs_interpolator.update_xs_by_temperature(
                temperature_1D,
                ppm1,
                rod_mask_flattened,
                water_temperature=water_temperature,
                binning_tolerance=bin_acc,
            )
            fission_xs = np.array([cell_xs[4] if len(cell_xs) > 4 else np.zeros(G) for cell_xs in mgxs_list])
            #mgxs_index_array = np.arange(N * N).reshape(mat_id_array.shape) #no need to redefine this every time
            
            M = xs_operator(
                N=N,
                mgxs_list=mgxs_list,
                mgxs_index_array=mgxs_index_array,
                dt=dt,
                k=k0,
                G=G,
                h_cell=h_cell,
            )
            RHS = backward_RHS(
                N=N,
                mgxs_list=mgxs_list,
                mgxs_index_array=mgxs_index_array,
                phi=phi0,
                C=C_old,
                dt=dt,
                G=G,
                h_cell=h_cell,
            )

            
            phi_new = spla.spsolve(M,RHS)
            if not np.all(np.isfinite(phi_new)):
                if not disable_stability_error:
                    raise FloatingPointError(
                        f"Non-finite flux produced at dt={dt}; reduce the timestep"
                    )
                elif disable_stability_error:
                    if not inf_flux_error: 
                        print(f'infinite flux found with dt={dt} and ppm = {ppm1}, run allowed to continue')
                    inf_flux_error = True

            phi_scale = max(np.max(np.abs(phi_new)), np.finfo(float).tiny)
            if np.min(phi_new) < -1e-10 * phi_scale:
                if not disable_stability_error:
                    raise FloatingPointError(
                        f"Flux lost positivity at dt={dt}; reduce the timestep"
                    )
                elif disable_stability_error:
                    if not pos_flux_error:
                        print(f'non-positive flux found with dt={dt} and ppm = {ppm1}, run allowed to continue')
                    pos_flux_error = True

            f_d_new = [build_f_d_array(mgxs_list, G, mgxs_index_array, N, h_cell, beta = B) for B in BETAS]

            DNP_prod = np.stack([
                (f_d @ phi_new) / k0
                for f_d in f_d_new
            ])

            C_new = (C0 + (dt * DNP_prod)) / (1 + (LAMBDAS[:, None] * dt)) #LAMBDAS[:, None] is the AI recommended way to avoid having shape mismatches

            T_2D_new = solve_temperature_backward_euler(
                phi_new,
                fission_xs,
                rod_mask,
                mat_id_array,
                temperature_2D_0,
                dt,
                h_cell,
            )
            

            T_change = np.max(np.abs(T_2D_new - T_2D_old))
            phi_change = (
                np.linalg.norm(phi_old - phi_new)
                / max(np.linalg.norm(phi_new), np.finfo(float).tiny)
            )
            precursor_norms = np.linalg.norm(C_new, axis=1)
            total_C_change = np.max(
                np.linalg.norm(C_old-C_new, axis=1)
                / np.maximum(precursor_norms, np.finfo(float).tiny)
            )

            
            if phi_change <= PHI_TOL and total_C_change <= C_TOL and T_change <= T_TOL:
                picard_converged = True
                break
            elif picard_iter == (MAX_PICARD_ITERS -1):
                print(f'Picard on time {t*dt} did not converge in {MAX_PICARD_ITERS} iterations\nFinal phi change = {phi_change}\nFinal C change = {total_C_change}\nFinal T change = {T_change}')

            #update old picard values
            phi_old = np.copy(phi_new)
            C_old = np.copy(C_new)
            T_2D_old = np.copy(T_2D_new)

        if not picard_converged:
            raise RuntimeError(
                f"Picard iteration did not converge at time {t*dt}"
            )

        power_history = np.append(
            power_history,
            total_reactor_power(
                phi_new,
                fission_xs,
                rod_mask,
                h_cell,
            ),
        )
        phi1 = np.copy(phi_new)
        C1 = np.copy(C_new)
        temperature_2D_1 = np.copy(T_2D_new) #included in case we want it later

        data.add_phi_and_C(phi1, C1)#####################################################################################
        data.add_temperature_map(temperature_2D_1, sparse=True)##########################################################
        data.add_max_temp_xs(mgxs_list)####################################################################
        
        phi0 = np.copy(phi1)
        C0 = np.copy(C1)
        temperature_2D_0 = np.copy(temperature_2D_1)
        max_temp_history.append(np.max(temperature_2D_0))

    data.add_misc(power_history) ##############################################################


    return power_history, max_temp_history, data


def run_null_transient():
    dt = 0.01 #0.1,0.2,0.4,0.8,1.6
    duration = 10
    power_history, max_temp_history, data = time_loop(ppm1=17000, N=50, duration=duration, dt=dt, MAX_PICARD_ITERS=15, PHI_TOL=0.001, C_TOL=0.001, T_TOL=0.001)
    #plotting
    import matplotlib.pyplot as plt
    time_history = np.arange(power_history.size) * dt
    plt.plot(time_history, power_history)
    plt.ylim(np.min(power_history) - 5, np.max(power_history) + 5)
    plt.xlabel('Time (s)')
    plt.ylabel('Total modeled linear power (W/cm)')
    plt.savefig('null_transient.svg', bbox_inches = 'tight')
    plt.show()

def run_transient_convergence_study():
    dt_values = np.array([1.25e-3/2, 1.25e-3, 2.5e-3, 5e-3, 1e-2])
    reference_dt = dt_values[0]/8  # 8x smaller than finest test dt
    duration = 0.2

    # Run reference simulation
    reference_power, reference_max_temp_history, _ = time_loop(
        ppm1=16500, N=50, duration=duration, dt=reference_dt,
        MAX_PICARD_ITERS=50, PHI_TOL=1e-8, C_TOL=1e-8
    )
    print(f"Completed reference simulation for dt={reference_dt}")

    errors = []
    for dt in dt_values:
        power_history, max_temp_history, _ = time_loop(
            ppm1=16500, N=50, duration=duration, dt=dt,
            MAX_PICARD_ITERS=50, PHI_TOL=1e-8, C_TOL=1e-8
        )
        
        # Integer striding avoids floating-point mismatch in np.intersect1d
        stride = round(dt / reference_dt)
        ref_sampled = reference_power[::stride]
        
        # Trim to equal length in case of off-by-one endpoint handling
        n_pts = min(len(ref_sampled), len(power_history))
        diff = ref_sampled[:n_pts] - power_history[:n_pts]
        
        # Time-integrated L2 norm (normalized by sqrt(dt))
        l2_norm = np.sqrt(dt * np.sum(diff**2))
        errors.append(l2_norm)
        print(f"dt={dt:.4e} | L2 error={l2_norm:.4e}")

    errors = np.array(errors)

    # Print observed order of convergence between consecutive dt values
    for i in range(len(dt_values) - 1):
        p = np.log(errors[i+1] / errors[i]) / np.log(dt_values[i+1] / dt_values[i])
        print(f"Observed order ({dt_values[i]:.4e} -> {dt_values[i+1]:.4e}): p = {p:.3f}")
    from matplotlib import pyplot as plt
    num_timesteps = np.rint(duration / dt_values).astype(int)
    sort_idx = np.argsort(num_timesteps)
    num_timesteps = num_timesteps[sort_idx]
    errors = errors[sort_idx]

    plt.loglog(num_timesteps, errors, marker='o', label='Backward Euler')
    ref_line1 = errors[0] * (num_timesteps / num_timesteps[0])**-1
    ref_line2 = errors[0] * (num_timesteps / num_timesteps[0])**-2
    plt.loglog(num_timesteps, ref_line1, '--', label='O(1/N) [slope -1]')
    plt.loglog(num_timesteps, ref_line2, ':', label='O(1/N^2) [slope -2]')
    
    plt.xlabel('Number of time steps')
    plt.ylabel('Time-integrated L2 error')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig('transient_convergence_study.svg', bbox_inches = 'tight')
    plt.show()

def run_stability_timestep_study():
    import matplotlib.pyplot as plt
    dt_values = np.array([0.1,4.7e-3]) #5e-3 appears to be breakpoint for 15800 ppm, actually breakpoint depends on number of iterations performed as positivity can be lost later on
    durations = 10*dt_values #integer multiple of both
    for dt, duration in zip(dt_values, durations):
        times = np.arange(0, duration+dt/2, dt)#half step to avoid the double step issue
        power_history, max_temp_history, _ = time_loop(
            ppm1=15800, N=50, duration=duration, dt=dt,
            MAX_PICARD_ITERS=100, PHI_TOL=1, C_TOL=1, 
            disable_stability_error=True
        )
        plt.plot(times, power_history, color='tab:blue', label='Linear Power')
        plt.xlabel('time (s)')
        plt.ylabel('Linear Power (W/cm)')
        plt.title(f'dt={dt}s, timesteps={len(times)}')
        plt.legend()
        plt.savefig(f'output/transient_stability_study_{dt}.png', bbox_inches = 'tight')
        plt.show()
        plt.close()

    #decaying to show unconditional stability
    decay_dt = 1000
    decay_duration = 25000
    times = np.arange(0, decay_duration+decay_dt/2, decay_dt)#half step to avoid the double step issue
    power_history, max_temp_history, _ = time_loop(
        ppm1=17500, N=50, duration=decay_duration, dt=decay_dt,
        MAX_PICARD_ITERS=100, PHI_TOL=1, C_TOL=1, 
        disable_stability_error=True
    )
    plt.plot(times, power_history, color='tab:blue', label='Linear Power')
    plt.xlabel('time (s)')
    plt.ylabel('Linear Power (W/cm)')
    plt.title(f'dt={decay_dt}s, timesteps={len(times)}')
    plt.legend()
    plt.savefig(f'output/decaying_transient_stability_study_{decay_dt}.png', bbox_inches = 'tight')
    plt.show()
    plt.close()
#%%
if __name__ == "__main__":
    duration = 30
    dt = 0.3
    power_history, max_temp_history, _ = time_loop(
                ppm1=16500, N=100, duration=duration, dt=dt,
                MAX_PICARD_ITERS=50, PHI_TOL=1e-3, C_TOL=1e-3, T_TOL = 1e-2
            )
    #Plotting
    from matplotlib import pyplot as plt
    plt.plot(max_temp_history, label='Max Temperature')
    plt.xlabel('Time step')
    plt.ylabel('Maximum Temperature (K)')
    plt.grid(True)
    plt.legend()
    plt.show()
# %%

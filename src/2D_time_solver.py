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
P = 1 - np.sum(BETAS)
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

#backwards euler rewrite
def xs_operator(N:int, mgxs_list:list, mgxs_index_array:np.ndarray, dt:float, k:float, G:int, h_cell:float):
        #all xs should be the new xs

        F = build_F_array(mgxs_list, G, mgxs_index_array, N, h_cell, prompt_factor=P)/k #divide by k to get the initial state corrected since it will likely never be k=1 exactly (proper way is to divide the nu by k but that is integrated with fission) using total fission as prompt fission

        A = sps.block_array(build_LHS_array(mgxs_list, G, mgxs_index_array, N, h_cell)) #same idea as constructing from coupled_eigensolver but again accounting for differing temperatures

        Vinv = build_Vinv_array(mgxs_list, G, mgxs_index_array, N, h_cell)

        M = (Vinv/dt) - (F-A)
        return M


def solve_kinetic_eigenstate(
    A,
    prompt_fission,
    delayed_fission,
    mgxs_list,
    mgxs_index_array,
    N,
    G,
    h_cell,
    initial_phi,
    max_iters=1000,
    tol=1e-7,
):
    phi = np.asarray(initial_phi, dtype=float).copy()
    phi /= np.linalg.norm(phi)
    k = 1.0

    for iteration in range(max_iters):
        delayed_source = np.zeros_like(phi)
        for precursor, f_d in enumerate(delayed_fission):
            delayed_source += build_lam_chi_C_array(
                mgxs_list,
                G,
                mgxs_index_array,
                N,
                h_cell,
                f_d @ phi,
                precursor,
                1.0,
            )

        phi_new = spla.spsolve(A, prompt_fission @ phi + delayed_source)
        k_new = np.linalg.norm(phi_new)
        phi_new /= k_new
        flux_change = np.linalg.norm(phi_new - phi)
        k_change = abs(k_new - k)
        phi = phi_new
        k = k_new
        if flux_change <= tol and k_change <= tol:
            return k, phi

    raise RuntimeError(
        f"Kinetic eigenstate did not converge in {max_iters} iterations"
    )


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
):
    """duration and dt (timestep) are both in seconds, duration must be an integer multiple of dt"""
    if dt <= 0:
        raise ValueError("dt must be positive")
    if duration < 0:
        raise ValueError("duration cannot be negative")
    num_steps = int(round(duration / dt))
    if not np.isclose(num_steps * dt, duration):
        raise ValueError("duration must be an integer multiple of dt")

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

    A = sps.block_array(
        build_LHS_array(
            mgxs_list,
            G,
            mgxs_index_array,
            N,
            h_cell,
        )
    )
    prompt_fission = build_F_array(
        mgxs_list,
        G,
        mgxs_index_array,
        N,
        h_cell,
        prompt_factor=P,
    )
    f_d0 = [build_f_d_array(mgxs_list, G, mgxs_index_array, N, h_cell, beta = B) for B in BETAS]
    k0, phi0 = solve_kinetic_eigenstate(
        A,
        prompt_fission,
        f_d0,
        mgxs_list,
        mgxs_index_array,
        N,
        G,
        h_cell,
        eigen_state["phi"],
    )
    initial_power = total_reactor_power(
        eigen_state["phi"],
        initial_fission_xs,
        rod_mask,
        h_cell,
    )
    phi0 *= initial_power / total_reactor_power(
        phi0,
        initial_fission_xs,
        rod_mask,
        h_cell,
    )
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
                raise FloatingPointError(
                    f"Non-finite flux produced at dt={dt}; reduce the timestep"
                )
            phi_scale = max(np.max(np.abs(phi_new)), np.finfo(float).tiny)
            if np.min(phi_new) < -1e-10 * phi_scale:
                raise FloatingPointError(
                    f"Flux lost positivity at dt={dt}; reduce the timestep"
                )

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

    data.add_misc(power_history) ##############################################################

    return power_history, data

#%%
if __name__ == "__main__":
    dt = 1e-5 #0.1,0.2,0.4,0.8,1.6
    duration = 1e-4
    power_history, data = time_loop(ppm1=16800, N=50, duration=duration, dt=dt, MAX_PICARD_ITERS=15, PHI_TOL=0.1, C_TOL=0.1)
    #plotting
    import matplotlib.pyplot as plt
    time_history = np.arange(power_history.size) * dt
    plt.plot(time_history, power_history)
    plt.xlabel('Time (s)')
    plt.ylabel('Total modeled linear power (W/cm)')
    plt.show()
    data.h5_export(f'output/time_step_data_{dt}.h5')##################################################################
# %%

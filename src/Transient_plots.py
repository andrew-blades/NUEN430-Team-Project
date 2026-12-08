#%%
from time_solver import *
import h5py
import numpy as np
import matplotlib.pyplot as plt 
from pathlib import Path
import scipy.sparse as sps
from meshing.mesh_builder import build_single_rod_mesh

#%%
def plot_temp_react(duration=30, dt = 0.3, ppm = 16000, N = 100, rerun = True, ignore_h5 = False):
    """Plot transient results.

    If rerun is False, dt and N must have been run before (duration does not
    select the file). If ignore_h5 is True, rerun solves in memory and skips
    saving the transient data to HDF5.
    """

    filename = f'transient_data_{dt}_{N}.h5'
    file_path = (Path(__file__).resolve().parent/ "output"/ "transient_data"/ filename)
    if rerun:
        power_history, max_temp_history, data = time_loop(ppm, duration, dt, N = N, MAX_PICARD_ITERS=10)
        if not ignore_h5:
            data.h5_export(filename)

        max_temps = np.asarray(data._T_max)
        times = np.asarray(data.time)
        ppms = np.asarray([data.PPM0, data.PPM1])
        lin_pows = np.asarray(data._power[0])
        temp_maps = [
            sps.csr_array((temp_entry[0], temp_entry[1], temp_entry[2]), shape=(N, N))
            for temp_entry in data.temperature_maps
        ]
    else:
        with h5py.File(file_path, 'r') as file:
            max_temps = file.attrs['maximum temperature']
            times = file.attrs['times']
            ppms = file.attrs['PPMs[initial, insertion]']
            lin_pows = file.attrs['linear-power']

            temp_map_data = []
            temp_map_indices = []
            temp_map_indptr = []
            for t in times:
                temp_map_data.append(file[f'{t}']["temperature-map-data"])
                temp_map_indices.append(file[f'{t}']["temperature-map-indices"])
                temp_map_indptr.append(file[f'{t}']["temperature-map-indptr"])
            temp_maps = [sps.csr_array((_data,indices,indptr),shape=(N,N)) for _data,indices,indptr in zip(temp_map_data, temp_map_indices, temp_map_indptr)]

    rod_mask = build_single_rod_mesh(n=N, quarter=False)[0] == 1
    average_rod_temps = np.array([
        np.mean(temp_map.toarray()[rod_mask] + 300.0)
        for temp_map in temp_maps
    ])

    def one():
        fig,ax = plt.subplots()
        ax.plot(times, max_temps, label = 'max temperature')
        ax.grid()
        ax.set_xlabel('time (s)')
        ax.set_ylabel('Maximum Temperature (K)')
        ax.legend()
        ax.set_title(f'Maximum temperature over time, PPM0={ppms[0]}, PPM1={ppms[1]}')
        plt.show()
        plt.close()

    def two():
        fig2,ax2 = plt.subplots()
        power_line, = ax2.plot(times, lin_pows, color='tab:blue', label='Linear Power')
        ax2.grid()
        ax2.set_xlabel('time (s)')
        ax2.set_ylabel('Linear Power (W/cm)', color='tab:blue')

        temp_ax = ax2.twinx()
        temp_line, = temp_ax.plot(
            times,
            average_rod_temps,
            color='tab:red',
            label='Average Rod Temperature',
        )
        temp_ax.set_ylabel('Average Rod Temperature (K)', color='tab:red')
        ax2.legend(handles=[power_line, temp_line])
        ax2.set_title(f'Linear power over time, PPM0={ppms[0]}, PPM1={ppms[1]}')
        plt.show()
        plt.close()

    def three():
        plt.imshow(temp_maps[0].toarray()+300, origin='lower', cmap='hot', interpolation='nearest')
        plt.colorbar(label=f'Temperature (K)')
        plt.title(f'Temperature at t = {times[0]} [PPM0={ppms[0]}, PPM1={ppms[1]}]')
        plt.show()
        plt.close()

    def four():
        plt.imshow(temp_maps[-1].toarray()+300, origin='lower', cmap='hot', interpolation='nearest')
        plt.colorbar(label=f'Temperature (K)')
        plt.title(f'Temperature at t = {times[-1]} [PPM0={ppms[0]}, PPM1={ppms[1]}]')
        plt.show()
        plt.close()

    def five():
        plt.imshow((temp_maps[-1].toarray() - temp_maps[0].toarray()), origin='lower', cmap='hot', interpolation='nearest')
        plt.colorbar(label=f'ΔT (K) from t={times[0]}s to t={times[-1]}')
        plt.title(f'Change in temperature over the whole duration PPM0={ppms[0]}, PPM1={ppms[1]}')
        plt.show()
        plt.close()      


    def six():
        lowest_temp_ind = np.where(max_temps == np.min(max_temps))[0][0]
        highest_temp_ind = np.where(max_temps == np.max(max_temps))[0][0]
        min_xs = scatter_xs[lowest_temp_ind].toarray()
        min_val = np.min(min_xs)
        max_xs = scatter_xs[highest_temp_ind].toarray()
        max_val = np.max(max_xs)
        #figs,(axs1,axs2) = plt.subplots(1,2, figsize=(10,5))
        #im1=axs1.imshow(min_xs, origin='lower', cmap='viridis', interpolation='nearest', vmin=min_val, vmax=max_val)
        #im2=axs2.imshow(max_xs, origin='lower', cmap='viridis', interpolation='nearest', vmin=min_val, vmax=max_val)
        #figs.colorbar(im1, ax=(axs2,axs1), label=f'xs (cm^-1)')
        #figs.suptitle(f'Scattering XS (cm-1) [PPM0={ppms[0]}, PPM1={ppms[1]}]')
        #axs1.set_title(f'max_T0={max_temps[0]}')
        #axs2.set_title(f'max_T_all = {max_temps[highest_temp_ind]}')
        #axs1.set_xticks(np.arange(0,G,dtype='int32'))
        #axs1.set_yticks(np.arange(0,G,dtype='int32'))
        #axs2.set_xticks(np.arange(0,G,dtype='int32'))
        #axs2.set_yticks(np.arange(0,G,dtype='int32'))
        plt.imshow((max_xs-min_xs), origin='lower', cmap='viridis', interpolation='nearest')
        plt.colorbar(label=f'ΔScattering XS (cm-1)')
        plt.xticks(np.arange(0,G,dtype='int32'))
        plt.yticks(np.arange(0,G,dtype='int32'))
        plt.xlabel('to group (g-1)')
        plt.ylabel('from group (h-1)')
        plt.gca().xaxis.set_inverted(True)
        plt.gca().yaxis.set_inverted(True)
        plt.title(f'ΔScattering XS from T={np.min(max_temps):.1F} to T_max={np.max(max_temps):.1f}')
        plt.show()
        plt.close()
        
    # one()
    two()
    # three()
    # four()
    # five()

#%%
if __name__ == "__main__":
    plot_temp_react(1, 0.02, 16000, N=50, rerun = True, ignore_h5=True)

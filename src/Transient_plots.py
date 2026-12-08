#%%
from time_solver import *
import h5py
import matplotlib.pyplot as plt 
from pathlib import Path
import scipy.sparse as sps

#%%
def plot_temp_react(duration=30, dt = 0.3, ppm = 16000, N = 100, rerun = True):
    """"plots a selection of data from the transient solver (max T over time, linear power over time, final, initial, and ΔT temperature maps)
    if rerun == False then the dt and N must have been run before (duration does not select the file)"""

    filename = f'transient_data_{dt}_{N}.h5'
    file_path = (Path(__file__).resolve().parent/ "output"/ "transient_data"/ filename)
    if rerun:
        power_history, max_temp_history, data = time_loop(ppm, duration, dt, N = N, MAX_PICARD_ITERS=10)
        data.h5_export(filename)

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
        ax2.plot(times, lin_pows, label = 'Linear Power')
        ax2.grid()
        ax2.set_xlabel('time (s)')
        ax2.set_ylabel('Linear Power (W/cm)')
        ax2.legend()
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
        
    one()
    two()
    three()
    four()
    five()

#%%
if __name__ == "__main__":
    plot_temp_react(20, 0.5, 18500, N=75, rerun = True)

# %%

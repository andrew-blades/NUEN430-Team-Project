#%%
from time_solver import *
import h5py
import matplotlib.pyplot as plt 
from pathlib import Path
import scipy.sparse as sps

#%%
def plot_temp_react(rerun = True):
    dt = 0.3
    filename = f'transient_data_{dt}.h5'
    file_path = (Path(__file__).resolve().parent/ "output"/ "transient_data"/ filename)
    if rerun:
        power_history, data = time_loop(16000, 30, dt)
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
        temp_maps = [sps.csr_array((_data,indices,indptr),shape=(100,100)) for _data,indices,indptr in zip(temp_map_data, temp_map_indices, temp_map_indptr)]

    def one():
        fig,ax = plt.subplots()
        ax.plot(times, max_temps, label = 'max temperature')
        ax.grid()
        ax.set_xlabel('time (s)')
        ax.set_ylabel('Maximum Temperature (K)')
        ax.legend()
        ax.set_title(f'Maximum temperature over time, PPM0={ppms[0]}, PPM1={ppms[1]}')
        plt.show()

    def two():
        fig2,ax2 = plt.subplots()
        ax2.plot(times, lin_pows, label = 'Linear Power')
        ax2.grid()
        ax2.set_xlabel('time (s)')
        ax2.set_ylabel('Linear Power (W/cm)')
        ax2.legend()
        ax2.set_title(f'Linear power over time, PPM0={ppms[0]}, PPM1={ppms[1]}')
        plt.show()

    def three():
        plt.imshow(temp_maps[0].toarray()+300, origin='lower', cmap='hot', interpolation='nearest')
        plt.colorbar(label=f'Temperature (K) at t = {times[0]}')
        plt.show()

    def four():
        plt.imshow(temp_maps[-1].toarray()+300, origin='lower', cmap='hot', interpolation='nearest')
        plt.colorbar(label=f'Temperature (K) at t = {times[-1]}')
        plt.show()
    
    one()
    two()
    #three()
    #four()

#%%
if __name__ == "__main__":
    plot_temp_react(rerun = False)

    
        
    


# %%

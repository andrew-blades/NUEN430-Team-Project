#%%
from mgxs_gen import mgxs_gen
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import h5py
from pathlib import Path

#group structure used for the project, can be changed
e_edges = energy_edges=[0, 0.025, 1, 10**6, 10**7]

#criticality search
def criticality_search(temp_search=650, ppm_initial = [16000,18000], search_limit = 50, tol =1e-3):
    """WARNING: will run open mc many times
    tries to find a critical ppm value at a given temperature from openmc data
    Arguments:
    temp_search: temperature in Kelvin to set the fuel to
    ppm_initial: an upper and lower bounding guess
    search_limit: how many times to ry to find criticality
    tol: how close k_eff needs to be to declare criticality"""
    sequence = []
    ppm_1 = ppm_initial[0]
    ppm_2 = ppm_initial[1]
    reuse_1 = False
    reuse_2 = False
    for i in range(search_limit):

        ppm_mid = int((ppm_1+ppm_2)/2)
        sequence.append((int(ppm_1),int(ppm_2)))
        k_mid = mgxs_gen(e_edges, temp_search, boron_ppm=ppm_mid, to_file=False)

        if np.abs(k_mid-1) < (tol):
            print(f'ppm path taken with final keff = {k_mid} at ppm = {ppm_mid}:\n{sequence}')
            break
        elif k_mid < 1:
            #ppm_1 unchanged want to reuse keff_1
            ppm_2 = ppm_mid #ppm too high, cap ppm 
        elif k_mid > 1:
            #ppm_2 unchanged want to reuse keff_2
            ppm_1 = ppm_mid #ppm too low, up ppm
        if i == search_limit-1:
            print(f'did not find an acceptable keff in {search_limit} tries\nfinal keff = {k_mid} at ppm = {ppm_mid}')
            print(f'ppm sequence = {sequence}')

#bulk file generation
def generate_project_xs():
    """takes no argument, generates the cross sections at the temperatures and ppms used for the project
    WARNING: will run openmc many times"""
    temps = np.array([294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800, 1000, 1200]) #all available temperatures, no intermediate temps,  make these folders ahead of time
    ppms = np.array([10000,16000,16400,16500, 17000, 17500, 18000, 25000])
    for temp in temps:
        for ppm in ppms:
            mgxs_gen(energy_edges=e_edges,fuel_temperature=temp, boron_ppm = ppm)
    print('FINISHED')

def ppm_vs_keff(lowest=12000, highest=23000, steps=30, search_temp=300, rerun=True):
    """WARNING: will run openmc many times
    Creates a plot of keff vs ppm from openmc data
    Arguments:
    lowest: lower bound of ppms
    highest: upper bound of ppms
    steps: how many steps in between lowest and highest to use (also determines 1:1 how many times openmc will run)
    search_temp: temperature to set the fuel to in Kelvin"""
    beta = 0.006400000000000001
    file_path = (Path(__file__).resolve().parent/".."/".."/"output"/"reference_data")
    if file_path.exists() == False:
        file_path.mkdir(parents=True, exist_ok=True) #exist allowed anyway

    #part 1 of keff vs ppm
    if rerun:
        search_ppms = np.linspace(lowest, highest, steps)
        keffs = np.zeros_like(search_ppms, dtype = 'float64')
        for i, ppm in enumerate(search_ppms):
            keffs[i] = mgxs_gen(energy_edges=e_edges,fuel_temperature=search_temp, boron_ppm = ppm, to_file=False)
    else:
        h5_path = Path(file_path/f"keffs_vs_ppms_{search_temp}K.h5")
        with h5py.File(h5_path, 'r') as file:
            search_ppms = np.array(file['ppms'])
            keffs = np.array(file['keff'])
    
    #part 2 of keff vs ppm
    prompt_super = np.argsort(np.abs(keffs-(1+beta)))[0]
    print(f'closest ppm to 1$ insertion = {search_ppms[prompt_super]}')
    fit = sp.stats.linregress(search_ppms,keffs)
    fit_plot = fit[0]*search_ppms + fit[1]
    fig,ax = plt.subplots()
    ax.plot(search_ppms, keffs, label = 'search_ppms')
    ax.plot(search_ppms, fit_plot, label = f'{fit[0]:.4e}x + {fit[1]:.4e}')
    ax.vlines(search_ppms[prompt_super], 0.92,1.08, color='r', label='1$ insertion', linestyles='--')
    ax.set_xlabel('Boron ppm')
    ax.set_ylabel('K_eff')
    ax.set_title(f'{search_temp}K')
    ax.legend()
    ax.grid()
    fig_path = Path(file_path/f"keff_vs_ppm_{search_temp}K.png")
    fig.savefig(fig_path)

    if rerun:
        h5_path = Path(file_path/f"keffs_vs_ppms_{search_temp}K.h5")
        with h5py.File(h5_path, 'w') as file:
                file.attrs['Temperature'] = search_temp
                file.create_dataset(name='keff',data=keffs)
                file.create_dataset(name='ppms',data=search_ppms)

    return keffs, search_ppms


# %%
if __name__=='__main__':
    keffs, search_ppms = ppm_vs_keff(steps=200, search_temp = 650, rerun = False)
    
# %%

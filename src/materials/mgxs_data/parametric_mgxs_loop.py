#%%
from mgxs_gen import mgxs_gen
import numpy as np
#from rag_groups import e_edges
import matplotlib.pyplot as plt
import scipy as sp

e_edges = energy_edges=[0, 0.025, 1, 10**6, 10**7]
#%%
#criticality search
temp_search = 650
ppm_initial = [16000, 18000]
search_limit = 50
tol = 1*10**-3
sequence = []
ppm_1 = ppm_initial[0]
ppm_2 = ppm_initial[1]
reuse_1 = False
reuse_2 = False
for i in range(search_limit):

    ppm_mid = int((ppm_1+ppm_2)/2)
    sequence.append((int(ppm_1),int(ppm_2)))
    k_mid = mgxs_gen(e_edges, temp_search, boron_ppm=ppm_mid)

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
        
#%%
#bulk file generation
temps = np.array([294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800, 1000, 1200]) #all available temperatures, no intermediate temps,  make these folders ahead of time
ppms = np.array([10000,16000,16400,16500, 17000, 17500, 18000, 25000])
for temp in temps:
    for ppm in ppms:
        mgxs_gen(energy_edges=e_edges,fuel_temperature=temp, boron_ppm = ppm)
print('FINISHED')

#%%
#part 1 of reactivity vs ppm
search_ppms = np.linspace(12000, 23000, 200)
keffs = np.zeros_like(search_ppms, dtype = 'float64')
for i, ppm in enumerate(search_ppms):
    keffs[i] = mgxs_gen(energy_edges=e_edges,fuel_temperature=650, boron_ppm = ppm, to_file=False)
#%%
#part 2 of reactivity vs ppm
react = (keffs-1)/keffs
#react = keffs
fit = sp.stats.linregress(search_ppms,react)
fit_plot = fit[0]*search_ppms + fit[1]
fig,ax = plt.subplots()
ax.plot(search_ppms, react)
ax.plot(search_ppms, fit_plot, label = f'{fit[0]:.4e}x + {fit[1]:.4e}')
ax.set_xlabel('Boron ppm')
ax.set_ylabel('Reactivity')
ax.set_title('650K')
ax.legend()
ax.grid()

# %%
mgxs_gen(energy_edges=e_edges, fuel_temperature=300, boron_ppm=700)
# %%

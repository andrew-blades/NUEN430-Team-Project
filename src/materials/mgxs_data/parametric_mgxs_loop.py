#%%
from mgxs_gen import mgxs_gen
import numpy as np
from rag_groups import e_edges
#%%
temps = np.array([284, 294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800]) #all available temperatures, no intermediate temps,  make these folders ahead of time
ppms = np.array([0, 5, 10, 20, 50, 100, 150, 300, 700, 1300, 2500])
for temp in temps:
    for ppm in ppms:
        mgxs_gen(energy_edges=e_edges,temperature=temp, boron_ppm = ppm)
print('FINISHED')
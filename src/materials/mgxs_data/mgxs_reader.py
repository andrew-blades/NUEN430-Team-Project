import h5py
import numpy as np
import scipy.sparse as spp

def mgxs_read(temp, ppm):
    """Read data from an h5 file with the filepath mgxs_{temp}K/mgxs_{temp}K_{ppm}ppm.h5, provide a temperature and boron ppm"""
    mgxs_dict = {}
    with h5py.File(f"mgxs_{temp}K/mgxs_{temp}K_{ppm}ppm.h5", "r") as mgxs_file:
        for material in mgxs_file.keys():
            mgxs_dict[material] = {} #want nested dictionaries

            for key in mgxs_file[f"{material}/{temp}K"].keys():
                try:
                    mgxs_dict[material][key] = mgxs_file[f"{material}/{temp}K/{key}"][:]
                except TypeError: #scatter has nested items so needs to be skipped
                    continue
            mgxs_dict[material][f'S:scatter_matrix'] = mgxs_file[f"{material}/{temp}K/scatter_data/scatter_matrix"][:] #only 1 legendre order
            mgxs_dict[material][f'S:g_max'] = mgxs_file[f"{material}/{temp}K/scatter_data/g_max"][:]
            mgxs_dict[material][f'S:g_min'] = mgxs_file[f"{material}/{temp}K/scatter_data/g_min"][:]

        mgxs_dict['Energies'] = np.flip(mgxs_file.attrs['group structure']) #highest first

    return mgxs_dict

def convert_to_sparse(mgxs_dict):
    """Converts the given cross section data from the mgxs_read function into sparse arrays, also builds the scattering matrix, 
    Output format is a dictionary with subdictionaries ['Energies'] and ['materials'] with materials having the keys:
    't' = total, 'a'= absorption,'s' = scattering, 'vf' = nu-fission, 'f' = fission, 'X' = chi"""
    
    new_mgxs_dict = {} # to save memory, the goal is to not have the intermediate data for longer than necessary
    new_mgxs_dict['Energies'] = mgxs_dict['Energies']

    for material in ['Borated water', 'U-ZrH fuel']:#try to generalize these materials just don't know how
        new_mgxs_dict[material] = {}
        #---------- Building the 2D Scattering Matrix -----------
        N_groups = len(mgxs_dict[material]['S:g_max'])

        #TODO make work or delete this "proper" constructor
        num_entries = np.cumsum(np.array(mgxs_dict[material]['S:g_max']) - np.array(mgxs_dict[material]['S:g_min']) + 1, dtype = 'int32')
        indptr = np.insert(num_entries, 0, 0) #prepending 0 by inserting at pos 0 to make the final ptr array
        indices = np.array([]) #empty to allow for the first concatenation
        for i in range(N_groups): #plan is to join a bunch of linspaces together to make the indices
            maxi = mgxs_dict[material]['S:g_max'][i]
            mini = mgxs_dict[material]['S:g_min'][i]
            intermediate = np.linspace(mini-1,maxi,(maxi-(mini-1)), dtype = 'int32') #openmc outputs with group 1 as highest energy not group 0 so mini-1 fixes that
            indices = np.concatenate((np.copy(indices),np.copy(intermediate))) #copying because not quite sure how the memory allocation would work here

        Es = spp.csr_array((mgxs_dict[material]['S:scatter_matrix'], indices, indptr), shape=(N_groups,N_groups)).T #comes out as [i, j] = Es[i->j] so want the transpose

        new_mgxs_dict[material]['s'] = Es
        #------- End of Scattering Matrix ---------

        #doing this out of loop to hopefully improve speed
        new_mgxs_dict[material]['t'] = spp.csr_array(mgxs_dict[material]['total'])
        new_mgxs_dict[material]['a'] = spp.csr_array(mgxs_dict[material]['absorption'])
        new_mgxs_dict[material]['tot'] = spp.csr_array(mgxs_dict[material]['total'])
        if 'nu-fission' in mgxs_dict[material].keys():
            new_mgxs_dict[material]['vf'] = spp.csr_array(mgxs_dict[material]['nu-fission'])
            new_mgxs_dict[material]['f'] = spp.csr_array(mgxs_dict[material]['fission'])
            new_mgxs_dict[material]['X'] = spp.csr_array(mgxs_dict[material]['chi'])
        

    return new_mgxs_dict
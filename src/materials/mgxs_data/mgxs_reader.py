import h5py
import numpy as np
import scipy.sparse as spp
from pathlib import Path

def mgxs_read(fuel_temp, ppm, no_water):
    """Read data from an h5 file with the filepath mgxs_{temp}K/mgxs_{temp}K_{ppm}ppm.h5, provide a FUEL temperature and boron ppm"""
DEFAULT_MGXS_DIR = Path(__file__).resolve().parent / "mgxs"

def list_mgxs_temperatures(data_dir, ppm):
    """Returns the sorted fuel temperatures (ints, parsed from the file names) that have an h5 file for the given ppm in data_dir.
    Only exact mgxs_{T}K_{ppm}ppm.h5 names match, so *.h5Zone.Identifier files are ignored."""
    pattern = re.compile(rf"^mgxs_(\d+)K_{re.escape(str(ppm))}ppm\.h5$")
    temps = []
    for path in Path(data_dir).glob("mgxs_*K/mgxs_*K_*ppm.h5"):
        match = pattern.match(path.name)
        if match and path.parent.name == f"mgxs_{match.group(1)}K":
            temps.append(int(match.group(1)))
    return sorted(temps)

def mgxs_read(fuel_temp, ppm, no_water=False, data_dir=None):
    """Read data from an h5 file with the filepath mgxs_{temp}K/mgxs_{temp}K_{ppm}ppm.h5, provide a FUEL temperature and boron ppm.
    data_dir is the folder holding the mgxs_{temp}K folders (defaults to the mgxs folder next to this file)"""
    mgxs_dict = {}
    mgxs_path = (
        (Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent / "mgxs")
        / f"mgxs_{fuel_temp}K"
        / f"mgxs_{fuel_temp}K_{ppm}ppm.h5"
    )
    with h5py.File(mgxs_path, "r") as mgxs_file:
        for material in mgxs_file.keys():
            if no_water and material == 'Borated water':
                continue
            mgxs_dict[material] = {} #want nested dictionaries

            temp = list(mgxs_file[f"{material}"].keys())[0] #since the materials have different temperatures this must be read for the loop to know where to look

            for key in mgxs_file[f"{material}/{temp}"].keys():
                try:
                    mgxs_dict[material][key] = mgxs_file[f"{material}/{temp}/{key}"][:]
                except TypeError: #scatter has nested items so needs to be skipped
                    continue
            mgxs_dict[material][f'S:scatter_matrix'] = mgxs_file[f"{material}/{temp}/scatter_data/scatter_matrix"][:] #only 1 legendre order
            mgxs_dict[material][f'S:g_max'] = mgxs_file[f"{material}/{temp}/scatter_data/g_max"][:]
            mgxs_dict[material][f'S:g_min'] = mgxs_file[f"{material}/{temp}/scatter_data/g_min"][:]

        mgxs_dict['Energies'] = np.flip(mgxs_file.attrs['group structure']) #highest first

    return mgxs_dict

def convert_to_sparse(mgxs_dict:dict):
    """Builds the sparse scattering matrix from cross section data from the mgxs_read function, converts 
    """

    for material in (mgxs_dict.keys() - {'Energies'}):
        #print(material)
        #---------- Building the 2D Scattering Matrix -----------
        N_groups = len(mgxs_dict[material]['S:g_max'])

        num_entries = np.cumsum(np.array(mgxs_dict[material]['S:g_max']) - np.array(mgxs_dict[material]['S:g_min']) + 1, dtype = 'int32')
        indptr = np.insert(num_entries, 0, 0) #prepending 0 by inserting at pos 0 to make the final ptr array
        indices = np.array([], dtype = 'int32') #empty to allow for the first concatenation
        for i in range(N_groups): #plan is to join a bunch of linspaces together to make the indices
            maxi = mgxs_dict[material]['S:g_max'][i]
            mini = mgxs_dict[material]['S:g_min'][i]
            intermediate = np.arange(mini-1,maxi, dtype = 'int32') #openmc outputs with group 1 as highest energy not group 0 so mini-1 fixes that
            indices = np.concatenate((np.copy(indices),np.copy(intermediate))) #copying because not quite sure how the memory allocation would work here
        
        Es = spp.csr_array((mgxs_dict[material]['S:scatter_matrix'], indices, indptr), shape=(N_groups,N_groups)).T #comes out as [i, j] = Es[i->j] so want the transpose
        
        mgxs_dict[material]['s'] = Es
        #------- End of Scattering Matrix ---------

        #FIXME #4 Some diffusion constants get returned as NaN. 
        mgxs_dict[material]['D'] = 1/(3*mgxs_dict[material]['total']) #diffusion coefficient with the assumption that D = 1/3E_total since <mu> is unknown
        
    return mgxs_dict

def mgxs_cont(temp, ppm, give_energies = False, no_water = False):
    """Automatically reads the h5 files given a temperature and boron ppm, then combines to into two seperate lists based on the material and a vector for the energy edges.
    Returns fuel first and water second. 
    In each material list, the format is: scattering = [0], Absorption = [1], Total = [2], diffusion coefficient = [3],
    if applicable: Fission = [4], χ = [5], nu-fission = [6], chi-delayed = [7], inverse-velocity = [8], decay-rate=[9], beta=[10]  
    if no water is True and give_energies is False, only 1 item in a list will be given so indexing will be needed instead of unpacking"""
    mgxs_dict = convert_to_sparse(mgxs_read(temp, ppm, no_water))
    to_return = []

    if not no_water:
        water_cont = [mgxs_dict['Borated water']['s'], 
                          mgxs_dict['Borated water']['absorption'], 
                          mgxs_dict['Borated water']['total'],
                          mgxs_dict['Borated water']['D']
                          ]
        to_return.append(water_cont)       

    fuel_cont = [mgxs_dict['U-ZrH fuel']['s'],
                 mgxs_dict['U-ZrH fuel']['absorption'],
                 mgxs_dict['U-ZrH fuel']['total'],
                 mgxs_dict['U-ZrH fuel']['D'],
                 mgxs_dict['U-ZrH fuel']['fission'],
                 mgxs_dict['U-ZrH fuel']['chi'],
                 mgxs_dict['U-ZrH fuel']['nu-fission'],
                 mgxs_dict['U-ZrH fuel']['chi-delayed'],
                 mgxs_dict['U-ZrH fuel']['inverse-velocity'], #units of cm/s
                 mgxs_dict['U-ZrH fuel']['decay-rate'],
                 mgxs_dict['U-ZrH fuel']['beta']
                 ]
    to_return.append(fuel_cont)
    
    
    if give_energies:
        energy_edges = mgxs_dict['Energies']
        to_return.append(energy_edges)

    return to_return

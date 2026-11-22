import h5py
import numpy as np
import scipy.sparse as spp
import re
from pathlib import Path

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

def mgxs_read(fuel_temp, ppm, data_dir=None):
    """Read data from an h5 file with the filepath mgxs_{temp}K/mgxs_{temp}K_{ppm}ppm.h5, provide a FUEL temperature and boron ppm.
    data_dir is the folder holding the mgxs_{temp}K folders (defaults to the mgxs folder next to this file)"""
    mgxs_dict = {}
    mgxs_path = (
        Path(DEFAULT_MGXS_DIR if data_dir is None else data_dir)
        / f"mgxs_{fuel_temp}K"
        / f"mgxs_{fuel_temp}K_{ppm}ppm.h5"
    )
    with h5py.File(mgxs_path, "r") as mgxs_file:
        for material in mgxs_file.keys():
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

        num_entries = np.cumsum(np.array(mgxs_dict[material]['S:g_max']) - np.array(mgxs_dict[material]['S:g_min']) + 1, dtype = 'int32')
        indptr = np.insert(num_entries, 0, 0) #prepending 0 by inserting at pos 0 to make the final ptr array
        indices = np.array([], dtype = 'int32') #empty to allow for the first concatenation
        for i in range(N_groups): #plan is to join a bunch of linspaces together to make the indices
            maxi = mgxs_dict[material]['S:g_max'][i]
            mini = mgxs_dict[material]['S:g_min'][i]
            intermediate = np.arange(mini-1,maxi, dtype = 'int32') #openmc outputs with group 1 as highest energy not group 0 so mini-1 fixes that
            indices = np.concatenate((np.copy(indices),np.copy(intermediate))) #copying because not quite sure how the memory allocation would work here
        
        Es = spp.csr_array((mgxs_dict[material]['S:scatter_matrix'], indices, indptr), shape=(N_groups,N_groups)).T #comes out as [i, j] = Es[i->j] so want the transpose
        
        new_mgxs_dict[material]['s'] = Es
        #------- End of Scattering Matrix ---------

        #doing this without a loop to hopefully improve speed
        new_mgxs_dict[material]['t'] = np.array([mgxs_dict[material]['total']]) #using csc because in the mgxs_cont function, want row vectors to stack vertically, also means that it has to be backet wrapped to become 2D
        new_mgxs_dict[material]['a'] = np.array([mgxs_dict[material]['absorption']])

        #FIXME #4 Some diffusion constants get returned as NaN. 
        new_mgxs_dict[material]['D'] = np.array([1/(3*mgxs_dict[material]['total'])]) #diffusion coefficient with the assumption that D = 1/3E_total since <mu> is unknown
        
        if 'nu-fission' in mgxs_dict[material].keys():
            new_mgxs_dict[material]['vf'] = np.array([mgxs_dict[material]['nu-fission']])
            new_mgxs_dict[material]['f'] = np.array([mgxs_dict[material]['fission']])
            new_mgxs_dict[material]['X'] = np.array([mgxs_dict[material]['chi']])

    return new_mgxs_dict

def mgxs_cont(temp, ppm, as_list:bool = False):
    """Automatically reads the h5 files given a temperature and boron ppm, then combines to into two seperate matrices based on the material and another for the energy edges.
    Returns fuel first and water second. 
    In each material matrix, the format is: scattering = row ∈ [0, n_g), Absorption = row ∈ [n_g], Total = row ∈ [n_g+1], diffusion coefficient = row ∈ [n_g+2],
    if applicable: Fission = row ∈ [n_g+3], χ = row ∈ [n_g+4], nu-fission = row ∈ [n_g+5]  """
    mgxs_dict = convert_to_sparse(mgxs_read(temp, ppm))

    if as_list:
        water_cont = [mgxs_dict['Borated water']['s'], 
                      mgxs_dict['Borated water']['a'], 
                      mgxs_dict['Borated water']['t'],
                      mgxs_dict['Borated water']['D']
                      ]

        fuel_cont = [mgxs_dict['U-ZrH fuel']['s'],
                     mgxs_dict['U-ZrH fuel']['a'],
                     mgxs_dict['U-ZrH fuel']['t'],
                     mgxs_dict['U-ZrH fuel']['D'],
                     mgxs_dict['U-ZrH fuel']['f'],
                     mgxs_dict['U-ZrH fuel']['X'],
                     mgxs_dict['U-ZrH fuel']['vf']
                     ]
    
        energy_edges = mgxs_dict['Energies']

        return water_cont, fuel_cont, energy_edges



    else:
        water_cont = spp.vstack([mgxs_dict['Borated water']['s'], 
                                mgxs_dict['Borated water']['a'], 
                                mgxs_dict['Borated water']['t'],
                                mgxs_dict['Borated water']['D']
                                ])

        fuel_cont = spp.vstack([mgxs_dict['U-ZrH fuel']['s'],
                            mgxs_dict['U-ZrH fuel']['a'],
                            mgxs_dict['U-ZrH fuel']['t'],
                            mgxs_dict['U-ZrH fuel']['D'],
                            mgxs_dict['U-ZrH fuel']['f'],
                            mgxs_dict['U-ZrH fuel']['X'],
                            mgxs_dict['U-ZrH fuel']['vf']
                            ], format='csr')
    fuel_cont = spp.vstack([mgxs_dict['U-ZrH fuel']['s'],
                           mgxs_dict['U-ZrH fuel']['a'],
                           mgxs_dict['U-ZrH fuel']['t'],
                           mgxs_dict['U-ZrH fuel']['D'],
                           mgxs_dict['U-ZrH fuel']['f'],
                           mgxs_dict['U-ZrH fuel']['X'],
                           mgxs_dict['U-ZrH fuel']['vf']
                           ], format = 'csr')
    
    energy_edges = mgxs_dict['Energies']

    return water_cont, fuel_cont, energy_edges

def mgxs_temp_conbi(temps, ppm = 0):
    """Accepts a list or vector of FUEL temperatures and a single boron ppm value, returns a single matrix for all water cross sections at given temperatures 
    (note: water is always at 300K but due to the flux averaging it still changes when the fuel temperature changes) and ppm,
    and a single matrix of all fuel cross sections at the given temperatures.
    
    For water: format is temp i maps to rows [i・(n_g+3) , (i+1)・(n_g+3) )  with initial i = 0
        scattering maps to rows [i・(n_g+3), (i・(n_g+3)) + n_g ) ex: temp 3 scattering with 4 groups maps to [21, 25)
        absorption maps to row [(i・(n_g+3)) + n_g] ex: temp 3 absorption with 4 groups maps to [25]
        total maps to row [(i・(n_g+3)) + n_g + 1] ex: temp 3 total with 4 groups maps to [26]
        D maps to row [(i・(n_g+3)) + n_g + 1] ex: temp 3 D with 4 groups maps to [27]

    For fuel: format is temp i maps to rows [i・(n_g+6), (i+1)・(n_g+6) ) with initial i = 0
        scattering maps to rows [i・(n_g+6), (i・(n_g+3)) + n_g ) ex: temp 3 scattering with 4 groups maps to [30, 34)
        absorption maps to row [(i・(n_g+6)) + n_g] ex: temp 3 absorption with 4 groups maps to [34]
        total maps to row [(i・(n_g+6)) + n_g + 1] ex: temp 3 total with 4 groups maps to [35]
        D maps to row [(i・(n_g+3)) + n_g + 1] ex: temp 3 D with 4 groups maps to [36]
        fission maps to row [(i・(n_g+6)) + n_g + 3] ex: temp 3 fission with 4 groups maps to [37]
        X maps to row [(i・(n_g+6)) + n_g + 4] ex: temp 3 X with 4 groups maps to [38]
        nu-fission maps to row [(i・(n_g+6)) + n_g + 5] ex: temp 3 nu-fission with 4 groups maps to [39]"""

    if len(temps) == 1: return mgxs_cont(temps, ppm)

    xs_water_1, xs_fuel_1, energies = mgxs_cont(temps[0], ppm)
    for temp_single in temps[1:]:
        xs_water_2, xs_fuel_2, discard = mgxs_cont(temp_single, ppm)
        xs_water_1 = spp.vstack([xs_water_1.copy(), xs_water_2.copy()])
        xs_fuel_1 = spp.vstack([xs_fuel_1.copy(), xs_fuel_2.copy()])

    return xs_water_1, xs_fuel_1, energies

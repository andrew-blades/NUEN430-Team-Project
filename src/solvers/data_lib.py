import h5py
import numpy as np
import scipy.sparse as sps

class Data_Lib:
    def __init__(self, energy_edges, betas, lambdas, PPM0, PPM1, duration, dt):
        self.energy_edges = energy_edges
        self.betas = betas
        self.lambdas = lambdas
        self.PPM0 = PPM0
        self.PPM1 = PPM1
        self.num_delayed_groups = len(betas)
        self.duration = duration
        self.dt = dt
        self.time = np.arange(0, duration+dt, dt) #might need to change the stop
        self.temperature_maps = len(self.time) * [None]

        self._phi = len(self.time) * [None]
        self._C = len(self.time) * [None]
        self._power = len(self.time) * [None]

        self.water_scatter_xs_data = len(self.time) * [None]
        self.water_scatter_xs_indices = len(self.time) * [None]
        self.water_scatter_xs_indptr = len(self.time) * [None]
        self.water_absorption = len(self.time) * [None]
        self.water_total = len(self.time) * [None]
        self.water_D = len(self.time) * [None]
        self.water_Vinv = len(self.time) * [None]

        self.fuel_scatter_xs_data = len(self.time) * [None]
        self.fuel_scatter_xs_indices = len(self.time) * [None]
        self.fuel_scatter_xs_indptr = len(self.time) * [None]
        self.fuel_absorption = len(self.time) * [None]
        self.fuel_total = len(self.time) * [None]
        self.fuel_D = len(self.time) * [None]
        self.fuel_Vinv = len(self.time) * [None]
        self.fuel_fission = len(self.time) * [None]
        self.fuel_chi = len(self.time) * [None]
        self.fuel_nu_fission = len(self.time) * [None]
        self.fuel_chi_delayed = len(self.time) * [None]
        #self.corrected_fission = len(self.time) * [None]


        self._xs_data_indices = len(self.time) * [None]

    def add_xs_data(self, xs_data, xs_data_indices):
        water_scatter_all = [xs[0] for xs in xs_data if len(xs) < 6]
        water_scatter_data = [scatter.data for scatter in water_scatter_all]
        water_scatter_indices = [scatter.indices for scatter in water_scatter_all]
        water_scatter_indptr = [scatter.indptr for scatter in water_scatter_all]
        self.water_scatter_xs_data.append(water_scatter_data)
        self.water_scatter_xs_indices.append(water_scatter_indices)
        self.water_scatter_xs_indptr.append(water_scatter_indptr)
        #above is done this way because h5 will not store sparse matrices so these are the elements necessary to reconstruct the sparse matrix
        water_other_xs = [xs[1:] for xs in xs_data if len(xs) < 6]
        self.water_absorption.append(xs[0] for xs in water_other_xs)
        self.water_total.append(xs[1] for xs in water_other_xs)
        self.water_D.append(xs[2] for xs in water_other_xs)
        self.water_Vinv.append(xs[3] for xs in water_other_xs) 


        fuel_scatter_all = [xs[0] for xs in xs_data if len(xs) > 6]
        fuel_scatter_data = [scatter.data for scatter in fuel_scatter_all]
        fuel_scatter_indices = [scatter.indices for scatter in fuel_scatter_all]
        fuel_scatter_indptr = [scatter.indptr for scatter in fuel_scatter_all]
        self.fuel_scatter_xs_data.append(fuel_scatter_data)
        self.fuel_scatter_xs_indices.append(fuel_scatter_indices)
        self.fuel_scatter_xs_indptr.append(fuel_scatter_indptr)

        fuel_other_xs = [xs[1:] for xs in xs_data if len(xs) > 6]
        self.fuel_absorption.append(xs[0] for xs in fuel_other_xs)
        self.fuel_total.append(xs[1] for xs in fuel_other_xs)
        self.fuel_D.append(xs[2] for xs in fuel_other_xs)
        self.fuel_fission.append(xs[3] for xs in fuel_other_xs)
        self.fuel_chi.append(xs[4] for xs in fuel_other_xs)
        self.fuel_nu_fission.append(xs[5] for xs in fuel_other_xs)  
        self.fuel_chi_delayed.append(xs[6] for xs in fuel_other_xs)
        self.fuel_Vinv.append(xs[7] for xs in fuel_other_xs) 

        self._xs_data_indices.append(xs_data_indices)

    #def add_corrected_fission(self, corr_fiss):
        #self.corrected_fission.append(corr_fiss)

    def add_temperature_map(self, temp_map, sparse = False):
        """Stores the 2D temperatrure map at current call. 
        if sparse == True then stores the sparse form of the map by subtracting 300.0K from every temperature, this means that readding the 300K will be necessary to getting accurate results"""
        if sparse:
            temperature_intermediate = sps.csr_array(temp_map - 300.0)
            temp_data = temperature_intermediate.data
            temp_indices = temperature_intermediate.indices
            temp_indptr = temperature_intermediate.indptr
            self.temperature_maps.append([temp_data, temp_indices, temp_indptr])
        else:
            self.temperature_maps.append(temp_map)

    def add_phi_and_C(self, phi, C):
        self._phi.append(phi)
        self._C.append(C)

    def add_misc(self, power): #catch all for anything else to add
        self._power.append(power)

    def h5_export(self, filename):
        file = h5py.File(filename, "w")
        try:
            file.attrs['num_energy_groups'] = len(self.energy_edges) - 1
            file.attrs['group edges'] = self.energy_edges
            file.attrs['num_delayed_groups'] = self.num_delayed_groups
            file.attrs['PPMs[initial, insertion]'] = np.array([self.PPM0, self.PPM1]) #no lists allowed in h5
            file.attrs['BETAS'] = self.betas
            file.attrs['LAMBDAS'] = self.lambdas
            file.attrs['times'] = self.time

            #phi_stack = np.stack(self._phi, axis = '0') #storing a bunch of row vectors #means that to get the right time step will have to index the correct vector in stack
            #C_stack = np.stack(self._C, axis = '0')
            for i,t in enumerate(self.time):
                file[f'{t}']['flux-spectra'] = self._phi[i]
                file[f'{t}']['DNP-conc'] = self._C[i]
                file[f'{t}']['Linear-power'] = self._power[i]

                if len(self.temperature_maps[i]) > 1:
                    file[f'{t}']['temperature-map-data'] = self.temperature_maps[i][0]
                    file[f'{t}']['temperature-map-indices'] = self.temperature_maps[i][1]
                    file[f'{t}']['temperature-map-indptr'] = self.temperature_maps[i][2]

                elif len(self.temperature_maps[i]) == 1:
                    file[f'{t}']['temperature-map'] = self.temperature_maps[i]

                #due to the nature of each xs list having many temperatures, it will be stored at each time step as one big stack, unstacking (using the correct indices, should be the mgxs_index_array but will require some work) will be needed to use the xs 
                file[f'{t}']['fuel']['absorption'] = np.stack(self.fuel_absorption[i], axis = 0)
                file[f'{t}']['fuel']['total'] = np.stack(self.fuel_total[i], axis=0)
                file[f'{t}']['fuel']['D'] = np.stack(self.fuel_D[i], axis=0)
                file[f'{t}']['fuel']['fission'] = np.stack(self.fuel_fission[i], axis=0)
                file[f'{t}']['fuel']['chi'] = np.stack(self.fuel_chi[i], axis=0)
                file[f'{t}']['fuel']['nu-fission'] = np.stack(self.fuel_nu_fission[i], axis=0)
                file[f'{t}']['fuel']['chi-delayed'] = np.stack(self.fuel_chi_delayed[i], axis=0) #indexing for this one will require slicing the necessary index (depends on the number of delayed groups)
                file[f'{t}']['fuel']['V-inv'] = np.stack(self.fuel_Vinv[i], axis=0)
                #file[f'{t}']['fuel']['corrected-fission'] = np.stack(self.corrected_fission[i], axis=0)

                file[f'{t}']['water']['absorption'] = np.stack(self.water_absorption[i], axis = 0)
                file[f'{t}']['water']['total'] = np.stack(self.water_total[i], axis=0)
                file[f'{t}']['water']['D'] = np.stack(self.water_D[i], axis=0)
                file[f'{t}']['water']['V-inv'] = np.stack(self.water_Vinv[i], axis=0)

            file.close()

        except Exception as ERR:
            print('An error occured in making the h5 file, file will close')
            print(f'{ERR}')
            file.close()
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
        self._scatter_xs_data = len(self.time) * [None]
        #self._scatter_xs_indices = len(self.time) * [None]
        #self._scatter_xs_indptr = len(self.time) * [None]
        self._other_xs_data = len(self.time) * [None]
        self._xs_data_indices = len(self.time) * [None]

    def add_xs_data(self, xs_data, xs_data_indices):
        scatter_data = [scatter.data for scatter in xs_data[:][0]]
        scatter_indices = [scatter.indices for scatter in xs_data[:][0]]
        scatter_indptr = [scatter.indptr for scatter in xs_data[:][0]]
        self._scatter_xs_data.append([scatter_data, scatter_indices, scatter_indptr])
        #self._scatter_xs_indices.append(scatter_indices)
        #self._scatter_xs_indptr.append(scatter_indptr)
        #above is done this way because h5 will not store sparse matrices so these are the elements necessary to reconstruct the sparse matrix
        self._other_xs_data.append(xs_data[:][1:])
        self._xs_data_indices.append(xs_data_indices)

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
        file.attrs['energy_groups'] = len(self.energy_edges) - 1
        file.attrs['group structure'] = self.energy_edges
        file.attrs['num_delayed_groups'] = self.num_delayed_groups
        file.attrs['PPMs[initial, insertion]'] = np.array([self.PPM0, self.PPM1]) #no lists allowed in h5
        file.attrs['BETAS'] = self.betas
        file.attrs['LAMBDAS'] = self.lambdas
        file.attrs['times'] = self.time

        phi_stack = np.stack(self._phi, axis = '0') #storing a bunch of column vectors #means that to get the right time step will have to index the correct vector in stack
        C_stack = np.stack(self._C, axis = '0')
        file['flux-spectra'] = phi_stack
        file['DNP-conc'] = C_stack
        file['Linear-power'] = np.array([self._power])

        if type(self.temperature_maps[0]) == sps.sparray: #assumed that all maps are the same between sparse/dense, if they change just move the checks inside the loop and index with i
            for i,t in enumerate(self.time):
                file[f'{t}']['temperature-map-data'] = self.temperature_maps[i][0]
                file[f'{t}']['temperature-map-indices'] = self.temperature_maps[i][1]
                file[f'{t}']['temperature-map-indptr'] = self.temperature_maps[i][2]

        elif type(self.temperature_maps[0]) == np.ndarray:
            for i,t in enumerate(self.time):
                file[f'{t}']['temperature-map'] = self.temperature_maps[i]



        #TODO find a way to handle the list of list structures of the xs data, likely a more complicated/nested version of the temperature map method

        file.close()
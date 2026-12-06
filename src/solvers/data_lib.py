import h5py
import numpy as np
import scipy.sparse as sps

class Data_Lib:
    def __init__(self, energy_edges, betas, lambdas, duration, dt):
        self.energy_edges = energy_edges
        self.betas = betas
        self.lambdas = lambdas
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

    def h5_export:
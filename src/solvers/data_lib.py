import h5py
import numpy as np
import scipy.sparse as sps
import traceback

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

        self.temperature_maps = []
        self._phi = []
        self._C = []
        self._power = []
        self._T_max = []
        self._T_max_index = []

        #self.water_scatter_xs_data = []
        #self.water_scatter_xs_indices = []
        #self.water_scatter_xs_indptr = []
        #self.water_absorption = []
        #self.water_total = []
        #self.water_D = []
        #self.water_Vinv = []

        #self.fuel_scatter_xs_data = []
        #self.fuel_scatter_xs_indices = []
        #self.fuel_scatter_xs_indptr = []
        #self.fuel_absorption = []
        #self.fuel_total = []
        #self.fuel_D = []
        #self.fuel_Vinv = []
        #self.fuel_fission = []
        #self.fuel_chi = []
        #self.fuel_nu_fission = []
        #self.fuel_chi_delayed = []
        #self.corrected_fission = []

        self.scatter_xs_data = []   
        self.scatter_xs_indices = []
        self.scatter_xs_indptr = [] 
        self.absorption = []        
        self.total = []             
        self.D = []                 
        self.Vinv = []              
        self.fission = []           
        self.chi = []               
        self.nu_fission = []        
        self.chi_delayed = []  


        #self._xs_data_indices = []

    def add_xs_data(self, xs_data):#, xs_data_indices):
        water_scatter_all = [xs[0] for xs in xs_data if len(xs) < 6]
        water_scatter_data = [scatter.data for scatter in water_scatter_all]
        water_scatter_indices = [scatter.indices for scatter in water_scatter_all]
        water_scatter_indptr = [scatter.indptr for scatter in water_scatter_all]
        self.water_scatter_xs_data.append(water_scatter_data)
        self.water_scatter_xs_indices.append(water_scatter_indices)
        self.water_scatter_xs_indptr.append(water_scatter_indptr)
        #above is done this way because h5 will not store sparse matrices so these are the elements necessary to reconstruct the sparse matrix
        water_other_xs = [xs[1:] for xs in xs_data if len(xs) < 6]
        self.water_absorption.append([xs[0] for xs in water_other_xs])
        self.water_total.append([xs[1] for xs in water_other_xs])
        self.water_D.append([xs[2] for xs in water_other_xs])
        self.water_Vinv.append([xs[3] for xs in water_other_xs]) 


        fuel_scatter_all = [xs[0] for xs in xs_data if len(xs) > 6]
        fuel_scatter_data = [scatter.data for scatter in fuel_scatter_all]
        fuel_scatter_indices = [scatter.indices for scatter in fuel_scatter_all]
        fuel_scatter_indptr = [scatter.indptr for scatter in fuel_scatter_all]
        self.fuel_scatter_xs_data.append(fuel_scatter_data)
        self.fuel_scatter_xs_indices.append(fuel_scatter_indices)
        self.fuel_scatter_xs_indptr.append(fuel_scatter_indptr)

        fuel_other_xs = [xs[1:] for xs in xs_data if len(xs) > 6]
        self.fuel_absorption.append([xs[0] for xs in fuel_other_xs])
        self.fuel_total.append([xs[1] for xs in fuel_other_xs])
        self.fuel_D.append([xs[2] for xs in fuel_other_xs])
        self.fuel_fission.append([xs[3] for xs in fuel_other_xs])
        self.fuel_chi.append([xs[4] for xs in fuel_other_xs])
        self.fuel_nu_fission.append([xs[5] for xs in fuel_other_xs])  
        self.fuel_chi_delayed.append([xs[6] for xs in fuel_other_xs])
        self.fuel_Vinv.append([xs[7] for xs in fuel_other_xs]) 

        #self._xs_data_indices.append(xs_data_indices)

    #def add_corrected_fission(self, corr_fiss):
        #self.corrected_fission.append(corr_fiss)

    def add_temperature_map(self, temp_map, sparse = False):
        """Stores the 2D temperatrure map at current call. 
        if sparse == True then stores the sparse form of the map by subtracting 300.0K from every temperature, this means that readding the 300K will be necessary to getting accurate results"""
        def get_T_max_index(temp_map): ################# STEP 1 of extracting the max temperature, used to save only the max temperature xs to h5 file #####################
            T_max = np.max(temp_map)
            temp_1D = temp_map.ravel(order='C')
            T_max_index = np.where(temp_1D == T_max)[0]
            return T_max, T_max_index

        T_max, T_max_index = get_T_max_index(temp_map)
        self._T_max.append(T_max)
        self._T_max_index.append(T_max_index)
        
        if sparse:
            temperature_intermediate = sps.csr_array(temp_map - 300.0)
            temp_data = temperature_intermediate.data
            temp_indices = temperature_intermediate.indices
            temp_indptr = temperature_intermediate.indptr
            self.temperature_maps.append([temp_data, temp_indices, temp_indptr])
        else:
            self.temperature_maps.append(temp_map)

    def add_max_temp_xs(self, xs_data):
        j =  self._T_max_index[0][-1] #since everything is created sequentially only need to use most recent
        scatter = xs_data[j][0]
        scatter_data = scatter.data
        scatter_indices = scatter.indices
        scatter_indptr = scatter.indptr
        self.scatter_xs_data.append(scatter_data)
        self.scatter_xs_indices.append(scatter_indices)
        self.scatter_xs_indptr.append(scatter_indptr)
        other_xs = xs_data[j][1:]
        self.absorption.append(other_xs[0])
        self.total.append(other_xs[1])
        self.D.append(other_xs[2])
        if len(other_xs) > 5:
            self.fission.append(other_xs[3])
            self.chi.append(other_xs[4])
            self.nu_fission.append(other_xs[5])  
            self.chi_delayed.append(other_xs[6])
            self.Vinv.append(other_xs[7]) 
        else: #means it is water
            self.Vinv.append(other_xs[4])   
            self.fission.append(0.0)    
            self.chi.append(0.0)        
            self.nu_fission.append(0.0) 
            self.chi_delayed.append(0.0)
                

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
            file.attrs['maximum temperature'] = np.array(self._T_max[0]) #max temperature at eeach timestep
            file.attrs['max temp 1D index'] = np.array(self._T_max_index[0]) #temperature_1D index where the max temperature is found


            for i, t in enumerate(self.time): #AI rewrite of this loop, insanely verbose
                step_group = file.create_group(f"{t}")

                # core fields
                if self._phi[i] is not None:
                    step_group.create_dataset("flux-spectra", data=np.asarray(self._phi[i]))

                if self._C[i] is not None:
                    step_group.create_dataset("DNP-conc", data=np.asarray(self._C[i]))

                if self._power[0][i] is not None:
                    step_group.create_dataset("Linear-power", data=np.asarray(self._power[0][i]))

                # temperature map
                if self.temperature_maps[i] is not None:
                    temp_entry = self.temperature_maps[i]

                    if isinstance(temp_entry, (list, tuple)) and len(temp_entry) == 3:
                        step_group.create_dataset("temperature-map-data", data=np.asarray(temp_entry[0]))
                        step_group.create_dataset("temperature-map-indices", data=np.asarray(temp_entry[1]))
                        step_group.create_dataset("temperature-map-indptr", data=np.asarray(temp_entry[2]))
                    else:
                        step_group.create_dataset("temperature-map", data=np.asarray(temp_entry))

                # xs index map if present
                #if self._xs_data_indices[i] is not None:
                #    step_group.create_dataset("xs-data-indices", data=np.asarray(self._xs_data_indices[i]))

                # fuel subgroup
                #fuel_group = step_group.create_group("fuel")

            #    if self.fuel_absorption[i] is not None:
            #        fuel_group.create_dataset("absorption", data=np.stack(self.fuel_absorption[i], axis=0))
            #    if self.fuel_total[i] is not None:
            #        fuel_group.create_dataset("total", data=np.stack(self.fuel_total[i], axis=0))
            #    if self.fuel_D[i] is not None:
            #        fuel_group.create_dataset("D", data=np.stack(self.fuel_D[i], axis=0))
            #    if self.fuel_fission[i] is not None:
            #        fuel_group.create_dataset("fission", data=np.stack(self.fuel_fission[i], axis=0))
            #    if self.fuel_chi[i] is not None:
            #        fuel_group.create_dataset("chi", data=np.stack(self.fuel_chi[i], axis=0))
            #    if self.fuel_nu_fission[i] is not None:
            #        fuel_group.create_dataset("nu-fission", data=np.stack(self.fuel_nu_fission[i], axis=0))
            #    if self.fuel_chi_delayed[i] is not None:
            #        fuel_group.create_dataset("chi-delayed", data=np.stack(self.fuel_chi_delayed[i], axis=0))
            #    if self.fuel_Vinv[i] is not None:
            #        fuel_group.create_dataset("V-inv", data=np.stack(self.fuel_Vinv[i], axis=0))

                # sparse scattering storage for fuel
                #if self.fuel_scatter_xs_data[i] is not None:
                #    fuel_scatter_group = fuel_group.create_group("scatter")
                #    for j in range(len(self.fuel_scatter_xs_data[i])):
                #        scatter_group = fuel_scatter_group.create_group(f"{j}")
                #        scatter_group.create_dataset("data", data=np.asarray(self.fuel_scatter_xs_data[i][j], dtype=np.float64))
                #        scatter_group.create_dataset("indices", data=np.asarray(self.fuel_scatter_xs_indices[i][j], dtype=np.int64))
                #        scatter_group.create_dataset("indptr", data=np.asarray(self.fuel_scatter_xs_indptr[i][j], dtype=np.int64))

                # water subgroup
            #    water_group = step_group.create_group("water")

            #    if self.water_absorption[i] is not None:
            #        water_group.create_dataset("absorption", data=np.stack(self.water_absorption[i], axis=0))
            #    if self.water_total[i] is not None:
            #        water_group.create_dataset("total", data=np.stack(self.water_total[i], axis=0))
            #    if self.water_D[i] is not None:
            #        water_group.create_dataset("D", data=np.stack(self.water_D[i], axis=0))
            #    if self.water_Vinv[i] is not None:
            #        water_group.create_dataset("V-inv", data=np.stack(self.water_Vinv[i], axis=0))

            #    # sparse scattering storage for water
            #    if self.water_scatter_xs_data[i] is not None:
            #        water_scatter_group = water_group.create_group("scatter")
            #        for j in range(len(self.water_scatter_xs_data[i])):
            #           scatter_group = water_scatter_group.create_group(f"{j}")
            #           scatter_group.create_dataset("data", data=np.asarray(self.water_scatter_xs_data[i][j], dtype=np.float64))
            #           scatter_group.create_dataset("indices", data=np.asarray(self.water_scatter_xs_indices[i][j], dtype=np.int64))
            #           scatter_group.create_dataset("indptr", data=np.asarray(self.water_scatter_xs_indptr[i][j], dtype=np.int64))


            #experimental code block for storing only the highest temperature cross sections at each timestep
                MT_group = step_group.create_group("max-temp-xs")
            # sparse scattering storage for fuel
                if self.scatter_xs_data[i] is not None:
                    scatter_group = MT_group.create_group("scatter")
                    scatter_group.create_dataset("data", data=np.asarray(self.scatter_xs_data[i], dtype=np.float64))
                    scatter_group.create_dataset("indices", data=np.asarray(self.scatter_xs_indices[i], dtype=np.int64))
                    scatter_group.create_dataset("indptr", data=np.asarray(self.scatter_xs_indptr[i], dtype=np.int64))

                if self.absorption[i] is not None:                                                      
                    MT_group.create_dataset("absorption", data=self.absorption[i])  
                if self.total[i] is not None:                                                           
                    MT_group.create_dataset("total", data=self.total[i])            
                if self.D[i] is not None:                                                               
                    MT_group.create_dataset("D", data=self.D[i])                    
                if self.fission[i] is not None:                                                         
                    MT_group.create_dataset("fission", data=self.fission[i])        
                if self.chi[i] is not None:                                                             
                    MT_group.create_dataset("chi", data=self.chi[i])                
                if self.nu_fission[i] is not None:                                                      
                    MT_group.create_dataset("nu-fission", data=self.nu_fission[i])  
                if self.chi_delayed[i] is not None:                                                     
                    MT_group.create_dataset("chi-delayed", data=self.chi_delayed[i])
                if self.Vinv[i] is not None:                                                            
                    MT_group.create_dataset("V-inv", data=self.Vinv[i])             

            file.close()

        except Exception as ERR:
            print('An error occured in making the h5 file, file will close')
            traceback.print_exc()
            #print()
            #print(j)
            file.close()
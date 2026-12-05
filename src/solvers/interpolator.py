import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from pathlib import Path
import sys

src_root = Path(__file__).resolve().parents[1]
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))

from materials.mgxs_data.mgxs_reader import *
import time

class MGXSInterpolator():
    """Pass the temperature and ppm points from which to read, and it caches them for fast interpolation of MGXS data.
    """
    def __init__(self, temperature_entries:list, ppm_entries:list):
        self.temperature_entries = temperature_entries
        self.ppm_entries = ppm_entries
        self.cached_xs = {(temp, ppm): None for temp in self.temperature_entries for ppm in self.ppm_entries}
        self._cache_mgxs()

    def _get_isotherm(self, temperatures, tol = 1e-1):
        temp_map = np.round(temperatures/tol)*tol #bucketing values that are the same within tolerance
        isotemps = np.unique(temp_map)
        isotherm_ind = [np.where(temp_map == isotemp) for isotemp in isotemps]
        #isotherm_ind[i] corresponds to array of indices at temperature = isotemps[i]
        return isotemps, isotherm_ind, temp_map

    def _get_mem_size(self):
        """AI generated - I wanted a dev option to see how much memory caching cost"""
        seen = set()

        def object_size(obj):
            obj_id = id(obj)
            if obj_id in seen:
                return 0
            seen.add(obj_id)

            if isinstance(obj, np.ndarray):
                return obj.nbytes
            if sps.issparse(obj):
                return sum(
                    object_size(getattr(obj, attribute))
                    for attribute in ("data", "indices", "indptr")
                    if hasattr(obj, attribute)
                )
            if isinstance(obj, dict):
                return sys.getsizeof(obj) + sum(
                    object_size(key) + object_size(value)
                    for key, value in obj.items()
                )
            if isinstance(obj, (list, tuple, set, frozenset)):
                return sys.getsizeof(obj) + sum(
                    object_size(item) for item in obj
                )

            return sys.getsizeof(obj)

        return object_size(self.cached_xs)

    def _cache_mgxs(self):
        print("Caching MGXS data...")
        time_start = time.time()
        for temp in self.temperature_entries:
            for ppm in self.ppm_entries:
                self.cached_xs[(temp, ppm)] = mgxs_cont(
                    int(temp),
                    ppm,
                    no_water=False,
                )
        print("MGXS cache populated.")
        print(f"Caching took {time.time() - time_start} seconds.")
        print(f"MGXS cache memory size: {self._get_mem_size()} bytes.")

    def xs_interp(self, temp, ppm, no_water = True):
        """Parameters:
            temp: the temperature to query at
            ppm: the ppm to query at
            gen_temps: array or list of temperatures that xs data was generated at
            gen_ppms: array or list of boron ppms that xs data was generated at
            no_water: whether to include water xs or not, no water by default. Note: if this is set to true instead of unpacking index [0] will be required"""
        gen_temps = np.asarray(self.temperature_entries)
        gen_ppms = np.asarray(self.ppm_entries)
        temp_cond = temp in self.temperature_entries #specified here because will be reused
        ppm_cond = ppm in self.ppm_entries

        to_return = []
        if temp_cond and ppm_cond:#case 1 perfect match
            cached_xs = self.cached_xs[(temp, ppm)]
            to_return.extend([cached_xs[1]] if no_water else cached_xs)
            return to_return
        
        elif temp_cond ^ ppm_cond: #case 2 single mismatch
            if ((temp > np.max(gen_temps)) or (temp < np.min(gen_temps))) or ((ppm>np.max(gen_ppms)) or (ppm<np.min(gen_ppms))):
                raise ValueError(f'given temp: {temp} or ppm: {ppm} not bounded by gen_temps: [{np.min(gen_temps), np.max(gen_temps)}] or gen_ppms: [{np.min(gen_ppms), np.max(gen_ppms)}]')
            #seperate function here because the xs are stored in a list so they will 'need' to be passed individually
            interp = lambda query, high, low, high_xs, low_xs: low_xs + (((query-low)*(high_xs-low_xs))/(high-low)) #basic linear interpolation here should work with scipy sparses aswell
            if not temp_cond: #since this is xor no need to check the other condition at the same time
                close_temps = gen_temps[np.argsort(np.abs(gen_temps-temp))[0:2]] #finds two closest temps by using argsort to find the closest indices
                hot = np.max(close_temps)
                cold = np.min(close_temps)
                if no_water:                                                                                               
                    fuel_hotter_xs = self.cached_xs[(hot, ppm)][1]
                    fuel_colder_xs = self.cached_xs[(cold, ppm)][1]
                else:
                    water_hotter_xs, fuel_hotter_xs = self.cached_xs[(hot, ppm)]
                    water_colder_xs, fuel_colder_xs = self.cached_xs[(cold, ppm)]
                    water_interp_xs = [interp(temp, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(water_hotter_xs, water_colder_xs)]
                    to_return.append(water_interp_xs)
                fuel_interp_xs = [interp(temp, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(fuel_hotter_xs, fuel_colder_xs)]
                to_return.append(fuel_interp_xs)
                return to_return
                
            elif not ppm_cond: # second since this is less likely to be the case
                close_ppms = gen_ppms[np.argsort(np.abs(gen_ppms-ppm))[0:2]]
                hot = np.max(close_ppms)    #copy and paste so variable names stay same                                                                                            
                cold = np.min(close_ppms)
                if no_water:                                                                                               
                    fuel_hotter_xs = self.cached_xs[(temp, hot)][1]
                    fuel_colder_xs = self.cached_xs[(temp, cold)][1]
                else:
                    water_hotter_xs, fuel_hotter_xs = self.cached_xs[(temp, hot)]
                    water_colder_xs, fuel_colder_xs = self.cached_xs[(temp, cold)]
                    water_interp_xs = [interp(ppm, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(water_hotter_xs, water_colder_xs)]
                    to_return.append(water_interp_xs)
                
                fuel_interp_xs = [interp(ppm, hot, cold, hot_xs, cold_xs) for hot_xs, cold_xs in zip(fuel_hotter_xs, fuel_colder_xs)]
                to_return.append(fuel_interp_xs)   
                return to_return            

        elif (not temp_cond) and (not ppm_cond): #case 3 double mismatch
            if ((temp > np.max(gen_temps)) or (temp < np.min(gen_temps))) or ((ppm>np.max(gen_ppms)) or (ppm<np.min(gen_ppms))):
                raise ValueError(f'given temp: {temp} or ppm: {ppm} not bounded by gen_temps: [{np.min(gen_temps), np.max(gen_temps)}] or gen_ppms: [{np.min(gen_ppms), np.max(gen_ppms)}]')
            #need to do 2D interpolation
            def bilinear_interp(temp_give, temp_1, temp_2, ppm_give, ppm_1, ppm_2, xs_11, xs_12, xs_21, xs_22):
                """_1 is the lower value _2 is the higher value xs_ab = xs @ temp_a, ppm_b"""
                R1 = ((temp_2-temp_give)/(temp_2-temp_1))*xs_11 + ((temp_give-temp_1)/(temp_2-temp_1))*xs_21
                R2 = ((temp_2-temp_give)/(temp_2-temp_1))*xs_12 + ((temp_give-temp_1)/(temp_2-temp_1))*xs_22
                f = ((ppm_2-ppm_give)/(ppm_2-ppm_1))*R1 + ((ppm_give-ppm_1)/(ppm_2-ppm_1))*R2
                return f
            close_temps = gen_temps[np.argsort(np.abs(gen_temps-temp))[0:2]]
            T_2 = np.max(close_temps)
            T_1 = np.min(close_temps)
            close_ppms = gen_ppms[np.argsort(np.abs(gen_ppms-ppm))[0:2]]
            ppm_2 = np.max(close_ppms) 
            ppm_1 = np.min(close_ppms)
            if no_water:
                fuel_xs_11 = self.cached_xs[(T_1, ppm_1)][1]
                fuel_xs_12 = self.cached_xs[(T_1, ppm_2)][1]
                fuel_xs_21 = self.cached_xs[(T_2, ppm_1)][1]
                fuel_xs_22 = self.cached_xs[(T_2, ppm_2)][1]
            else:
                water_xs_11, fuel_xs_11 = self.cached_xs[(T_1, ppm_1)]
                water_xs_12, fuel_xs_12 = self.cached_xs[(T_1, ppm_2)]
                water_xs_21, fuel_xs_21 = self.cached_xs[(T_2, ppm_1)]
                water_xs_22, fuel_xs_22 = self.cached_xs[(T_2, ppm_2)]
                water_interp_xs = [bilinear_interp(temp, T_1, T_2, ppm, ppm_1, ppm_2, xs_11, xs_12, xs_21, xs_22) for xs_11, xs_12, xs_21, xs_22 in zip(water_xs_11,water_xs_12,water_xs_21,water_xs_22)]
                to_return.append(water_interp_xs)
            
            fuel_interp_xs = [bilinear_interp(temp, T_1, T_2, ppm, ppm_1, ppm_2, xs_11, xs_12, xs_21, xs_22) for xs_11, xs_12, xs_21, xs_22 in zip(fuel_xs_11,fuel_xs_12,fuel_xs_21,fuel_xs_22)]
            to_return.append(fuel_interp_xs)
            return to_return

    def update_xs_by_temperature(
            self,
            temperatures_1D: np.ndarray,
            ppm: float,
            fuel_mask: np.ndarray,
            water_temperature: float,
            binning_tolerance:float = None
        ) -> list:
        """Return one complete MGXS record per spatial cell.

        Each fuel record is ordered as scattering, absorption, total, diffusion,
        fission, chi, nu-fission, delayed chi, and inverse velocity. Water records
        contain scattering, absorption, total, and diffusion. The outer list
        follows the input-cell order, so the result is indexed as
        ``mgxs[cell][cross_section][group]``. A nonzero ``binning_tolerance``
        groups nearby fuel temperatures before interpolation. Decay rates and
        betas are excluded.
        """
        #TODO #7 implement decay rate and betas return during interpolation
        temperatures = np.asarray(temperatures_1D)
        mask = np.asarray(fuel_mask)

        if temperatures.ndim != 1:
            raise ValueError("temperatures_1D must be one-dimensional")
        if mask.ndim != 1:
            raise ValueError("fuel_mask must be one-dimensional")
        if temperatures.shape != mask.shape:
            raise ValueError("temperatures_1D and fuel_mask must have the same length")
        if mask.dtype != np.bool_:
            raise TypeError("fuel_mask must contain booleans")
        if not np.any(mask):
            raise ValueError("fuel_mask must select at least one fuel temperature")
        fuel_temperatures = temperatures[mask]
        if binning_tolerance is not None and binning_tolerance != 0:
            isotemps, _, fuel_temperature_map = self._get_isotherm(
                fuel_temperatures,
                tol=binning_tolerance,
            )
            unique_fuel_temperatures = isotemps.tolist()
        else:
            fuel_temperature_map = fuel_temperatures
            unique_fuel_temperatures = list(
                dict.fromkeys(fuel_temperatures.tolist())
            )

        fuel_xs_by_temperature = {
            temp: self.xs_interp(temp, ppm, no_water=True)[0][:9]
            for temp in unique_fuel_temperatures
        }

        sample_xs = fuel_xs_by_temperature[unique_fuel_temperatures[0]]
        for fuel_xs in fuel_xs_by_temperature.values():
            if len(fuel_xs) < len(sample_xs):
                raise ValueError("interpolated cross sections have inconsistent lengths")
            for xs_index, sample in enumerate(sample_xs):
                if fuel_xs[xs_index].shape != sample.shape:
                    raise ValueError("interpolated cross sections have inconsistent shapes")

        water_xs = self.xs_interp(
            water_temperature,
            ppm,
            no_water=False,
        )[0]

        fuel_temperature_iterator = iter(fuel_temperature_map.tolist())
        return [
            fuel_xs_by_temperature[next(fuel_temperature_iterator)]
            if is_fuel
            else water_xs
            for is_fuel in mask
        ]


if __name__ == "__main__":
    interpolator = MGXSInterpolator([294, 300, 324, 350, 374, 400, 424, 450, 474, 500, 524, 550, 574, 600, 624, 650, 800, 1000, 1200], [17000, 17500, 18000])
    temperatures_1D = np.array([300, 312, 350, 530, 400])
    fuel_mask = np.array([True, True, True, True, True])
    updated_xs = interpolator.update_xs_by_temperature(temperatures_1D, 17000, fuel_mask, 300)
    #print(updated_xs)
    print("done")

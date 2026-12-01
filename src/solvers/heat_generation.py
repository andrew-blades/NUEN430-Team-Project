import numpy as np


def normalize_fission_heat(phi, fuel_fission_xs, fuel_mask, average_heat_w_cm3, energy_per_fission):
    """Scale group-major flux to the fuel-average heat rate; return flux and W/cm^3."""
    fuel_mask = np.asarray(fuel_mask, dtype=bool)
    fission_xs = np.asarray(fuel_fission_xs).reshape(-1)

    flux_by_group = np.asarray(phi).reshape((fission_xs.size, *fuel_mask.shape))
    heat_density = energy_per_fission * np.sum(
        flux_by_group * fission_xs[:, None, None], axis=0
    )
    heat_density = np.where(fuel_mask, heat_density, 0.0)
    average_unscaled_heat = np.mean(heat_density[fuel_mask])

    scale = average_heat_w_cm3 / average_unscaled_heat
    return np.asarray(phi) * scale, heat_density * scale

def get_isotherm(temp_map:np.ndarray, tol = 1e-1):
    temp_map = np.round(temp_map/tol)*tol #bucketing values that are the same within tolerance
    isotemps = np.unique(temp_map)
    isotherm_ind = [np.where(temp_map == isotemp) for isotemp in isotemps]
    #isotherm_ind[i] corresponds to array of indices at temperature = isotemps[i]
    return isotemps, isotherm_ind, temp_map

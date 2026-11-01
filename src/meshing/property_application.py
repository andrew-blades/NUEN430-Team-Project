import numpy as np
import yaml

DEBUG_THERMO_PROP_PATH = "src/materials/thermophysical.yaml"

def _extract_thermophysical_properties(materials):
    """
    Extract thermophysical properties from the given materials dictionary.

    Parameters:
    materials (dict): Dictionary containing material properties.

    Returns:
    tuple: A tuple containing material names [list], densities [np.ndarray], specific heats [np.ndarray], and thermal conductivities [np.ndarray].
    """
    material_names = list(materials)
    densities = np.array(
        [float(props["density"]["value"]) for props in materials.values()]
    )
    specific_heats = np.array(
        [float(props["Cp"]["value"]) for props in materials.values()]
    )
    thermal_conductivities = np.array(
        [float(props["thermal_conductivity"]["value"]) for props in materials.values()]
    )
    return material_names, densities, specific_heats, thermal_conductivities


def create_thermoprop_dense_matrices(template:np.ndarray, property_list: list, thermoprop_path:str):
    """
    Create dense matrices for the specified thermophysical properties based on the given template.

    Parameters:
    template (np.ndarray): The dense mesh array with material indices. Note: material indices should correspond to the order of materials in the YAML file.
    property_list (list): List of property names to create matrices for. Example: ["density", "specific_heat", "thermal_conductivity"]
    thermoprop_path (str): Path to the YAML file containing material properties.

    Returns:
    list: A list of dense matrices corresponding to the specified properties.
    """
    with open(thermoprop_path, "r") as f:
        materials = yaml.safe_load(f)
    material, densities, specific_heats, thermal_conductivities = (_extract_thermophysical_properties(materials))
    matrices_to_return = []
    for prop in property_list:
        match prop:
            case "density":
                property_values = densities
            case "specific_heat":
                property_values = specific_heats
            case "thermal_conductivity":
                property_values = thermal_conductivities
            case _:
                raise ValueError(f"Unsupported material property: {prop}")

        matrices_to_return.append(property_values[template])
    return matrices_to_return


def _test_thermophysical_property_extraction(path_str:str):
    """
    Test the extraction of thermophysical properties from the given materials dictionary.

    Parameters:
    path_str (str): Path to the YAML file containing material properties.
    """
    with open(path_str, "r") as f:
        materials = yaml.safe_load(f)
    material_names, densities, specific_heats, thermal_conductivities = _extract_thermophysical_properties(materials)
    print("Material Names:", material_names)
    print("Densities:", densities)
    print("Specific Heats:", specific_heats)
    print("Thermal Conductivities:", thermal_conductivities)


def _test_thermoprop_dense_matrices():
    """
    Test the creation of dense matrices for the specified thermophysical properties.

    Parameters:
    None

    Uses the global DEBUG_THERMO_PROP_PATH for the thermoprop_path.
    """
    template = np.array([[0, 1], [1, 0]])
    property_list = ["density", "specific_heat", "thermal_conductivity"]
    matrices = create_thermoprop_dense_matrices(template, property_list, DEBUG_THERMO_PROP_PATH)
    for matrix in matrices:
        print(matrix)

if __name__ == "__main__":
    with open(DEBUG_THERMO_PROP_PATH, "r") as f:
        materials = yaml.safe_load(f)
    _test_thermophysical_property_extraction(DEBUG_THERMO_PROP_PATH)
    _test_thermoprop_dense_matrices()

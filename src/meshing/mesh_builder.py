import numpy as np
import yaml
from pathlib import Path

#Loading constants
ROD_DIAMETER = None
ROD_PITCH = None
with (Path(__file__).resolve().parent / "dimensions.yaml").open("r") as f:
    dims = yaml.safe_load(f)
    ROD_DIAMETER = dims["rod_diameter"]
    ROD_PITCH = dims["rod_pitch"]


def build_empty_array(x_dim, y_dim, n):
    """
    Build an empty 2D array with specified dimensions and number of divisions.
    The array will have equal spacing in both x and y directions, determined by the number of divisions `n`.


    Parameters:
    x_dim (float): The length of the array in the x-direction.
    y_dim (float): The length of the array in the y-direction.
    n (int): The number of divisions in both x and y directions.

    Returns:
    array (ndarray): The initialized 2D array of zeros.
    hx (float): The spacing in the x-direction (and y-direction, since spacing is equal).

    """
    hx = x_dim / n
    array = np.zeros((n, n), dtype=np.float32)
    return array, hx

def build_square_rod(x_dim = ROD_PITCH, y_dim = ROD_PITCH, n = 100, quarter=False):
    """
    Build a 2D mesh for a square rod within a specified domain.

    Parameters:
    x_dim (float): The length of the domain in the x-direction.
    y_dim (float): The length of the domain in the y-direction.
    n (int): The number of divisions in both x and y directions. 
    quarter (bool): If True, build and return the fourth quadrant.

    Returns:
    array (ndarray): The nxn 2D array representing the mesh, with the rod region marked.
    hx (float): The spacing in the x-direction (and y-direction, since spacing is equal).

    """
    if quarter:
        x_dim /= 2
        y_dim /= 2
        array, hx = build_empty_array(x_dim, y_dim, n)
        rod_half = ROD_DIAMETER / 2
        cx, cy = x_dim / 2, y_dim / 2
        for i in range(n):
            for j in range(n):
                x = (i+0.5) * hx
                y = (j + 0.5) * hx
                if abs(x - cx) <= rod_half and abs(y - cy) <= rod_half:
                    array[i, j] = 1.0
        return array.astype(int), hx

    array, hx = build_empty_array(x_dim, y_dim, n)
    rod_half = ROD_DIAMETER / 2
    cx, cy = x_dim / 2, y_dim / 2
    for i in range(n):
        for j in range(n):
            x = (i + 0.5) * hx
            y = (j + 0.5) * hx
            if abs(x - cx) <= rod_half and abs(y - cy) <= rod_half:
                array[i, j] = 1.0
    return array.astype(int), hx

def build_single_rod_mesh(x_dim=ROD_PITCH, y_dim=ROD_PITCH, n=100, quarter=False):
    """
    Build a 2D mesh for a single rod within a specified domain.

    Parameters:
    x_dim (float): The length of the domain in the x-direction.
    y_dim (float): The length of the domain in the y-direction.
    n (int): The number of divisions in both x and y directions. 
    quarter (bool): If True, build and return the fourth quadrant.

    Returns:
    array (ndarray): The nxn 2D array representing the mesh, with the rod region marked.
    hx (float): The spacing in the x-direction (and y-direction, since spacing is equal).

    """
    if quarter:
        x_dim /= 2
        y_dim /= 2
        array, hx = build_empty_array(x_dim, y_dim, n)
        rod_radius = ROD_DIAMETER / 2
        cx, cy = x_dim / 2, y_dim / 2
        for i in range(n):
            for j in range(n):
                x = (i+0.5) * hx
                y = (j + 0.5) * hx
                if (x)**2 + (y)**2 <= rod_radius**2:
                    array[i, j] = 1.0
        return array.astype(int), hx

    array, hx = build_empty_array(x_dim, y_dim, n)
    rod_radius = ROD_DIAMETER / 2
    cx, cy = x_dim / 2, y_dim / 2
    #Just setting the values within rod radius to 1.0 to represent the rod, centered at (cx, cy)
    #Used AI, verified visually
    for i in range(n):
        for j in range(n):
            x = (i + 0.5) * hx
            y = (j + 0.5) * hx
            if (x - cx)**2 + (y - cy)**2 <= rod_radius**2:
                array[i, j] = 1.0
    return array.astype(int), hx

def pretty_print_mesh(mesh):
    """
    Pretty print a 2D mesh array.

    Parameters:
    mesh (ndarray): The 2D array representing the mesh.

    Returns:
    None
    """
    for row in mesh:
        for col in row:
            print(int(col), end=" ")
        print()

def _test_print_rod_mesh():
    """
    Test function to print the mesh of a single rod.
    The rod is placed at the center of the domain.
    The mesh is printed as integers, with 1 representing the rod region and 0 representing the empty space.
    """
    rod_mesh, hx = build_single_rod_mesh(ROD_PITCH, ROD_PITCH, 100)
    pretty_print_mesh(rod_mesh)
    return



if __name__ == "__main__":
    #_test_print_rod_mesh()
    rod_mesh_quarter, hx = build_single_rod_mesh(ROD_PITCH, ROD_PITCH, 50, quarter=False)
    pretty_print_mesh(rod_mesh_quarter)






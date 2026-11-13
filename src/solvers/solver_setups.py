import numpy as np
import scipy as sp

def harmonic_averager(array:np.ndarray):
    """Take in a 2D array of values, return the harmonic averages for the x and y faces
    
    Can be used for neutron diffusion coefficients or for thermal conductivity"""

    array_x_faces = 2.0 * (array[:, :-1] * array[:, 1:]) / (array[:, :-1] + array[:, 1:])
    #2 times (all but last row times all but first row) / (sum of the two) gives the harmonic mean. Repeats this for every column
    #Aka, 2 * top*bottom / (top + bottom)
    array_y_faces = 2.0 * (array[:-1, :] * array[1:, :]) / (array[:-1, :] + array[1:, :])

    return array_x_faces, array_y_faces


def create_column_major_cell_indices(array:np.ndarray):
    """Creates 1D arrays of indices for the inner and neighboring cells of a 2D array.
    Assigns column-major order indices to the entire array (ie. a 100x100 array would have indices 0 to 9999 from top left to bottom right indices in column-major order)
    Args:
        array: Any 2D numpy array of values
    Returns:
        k_grid: 2D array of 1D indices corresponding to the original 2D array
        inner_k, west_k, east_k, north_k, south_k: 1D arrays containing indices of the central and neighboring cells
    """
    grid_i, grid_j = np.meshgrid(np.arange(array.shape[0]), np.arange(array.shape[1]), indexing='ij')
    k_grid = grid_i *array.shape[1] + grid_j #k is going to be the index of our 2D -> 1D mapping
    inner_k = k_grid[1:-1, 1:-1].ravel(order='C') #1D indices of internal cells
    west_k  = k_grid[1:-1, :-2].ravel(order='C') #1D indices of cells that are the west neighbor to inner_k
    east_k  = k_grid[1:-1, 2:].ravel(order='C') #1D indices of cells that are the east neighbor to inner_k
    north_k = k_grid[:-2, 1:-1].ravel(order='C') #1D indices of cells that are the north neighbor to inner_k
    south_k = k_grid[2:, 1:-1].ravel(order='C') #1D indices of cells that are the south neighbor to inner_k


    return k_grid, inner_k, west_k, east_k, north_k, south_k


def harmonic_averages_to_sparse_entries(array_x_faces: np.ndarray, array_y_faces: np.ndarray):
    """Convert harmonic averages at cell faces to sparse matrix entries for internal cells. Column-major order is assumed for the input arrays.

    Args:
        array_x_faces: 2D array of harmonic averages at x faces
        array_y_faces: 2D array of harmonic averages at y faces

    Returns:
        a_Central, a_West, a_East, a_North, a_South: 1D arrays of sparse matrix entries corresponding to west, east, north, south neighbors, and central coefficient
    """
    a_West = array_x_faces[1:-1, :-1].ravel(order='C')
    a_East = array_x_faces[1:-1, 1:].ravel(order='C')
    a_North = array_y_faces[:-1, 1:-1].ravel(order='C')
    a_South = array_y_faces[1:, 1:-1].ravel(order='C')
    a_Central = a_West + a_East + a_North + a_South #Central coefficient for each internal cell
    return a_Central, a_West, a_East, a_North, a_South
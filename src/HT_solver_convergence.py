"""
Convergence study of the 2D heat conduction solver using the Method of Manufactured Solutions (MMS).

Steady state heat conduction:   -div( k grad(T) ) = q      (Dirichlet temperature on the outer faces)

For each geometry (cylindrical rod in water, square rod in water, uniform rod):
    1. Assign a temperature field T_exact(x, y)
    2. Solve analytically for the source q(x, y) that makes T_exact satisfy the equation
    3. Give that source (and the T_exact values on the outer faces) to the solver on N = 100, 200, 400, 800
    4. Compare the solver temperatures to T_exact with the L2 norm and plot the error vs N

Units follow the rest of the project: cm, W/cm-C, W/cm^3, K.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from meshing.mesh_builder import build_single_rod_mesh, build_square_rod, ROD_DIAMETER, ROD_PITCH
from meshing.property_application import create_thermoprop_dense_matrices

THERMOPHYSICAL_PATH = Path(__file__).resolve().parent / "materials" / "thermophysical.yaml"
N_LIST = [100, 200, 400, 800]

# Material index 0 = water, 1 = rod (order of materials in thermophysical.yaml)
K_WATER, K_ROD = create_thermoprop_dense_matrices(np.array([0, 1]), ["thermal_conductivity"], THERMOPHYSICAL_PATH)[0]

# Manufactured solution parameters
T_REFERENCE = 300.0  # K
TEMPERATURE_AMPLITUDE = 1.0  # K
WAVE_AMPLITUDE = 0.5  # unitless, strength of the sinusoidal modulation
WAVE_NUMBER = 2.0 * np.pi / ROD_PITCH  # 1/cm, one full wave across the domain
DOMAIN_CENTER = ROD_PITCH / 2.0  # cm, the rod is centered in the domain


# ----------------------------------------------------------------------------------------------
# Manufactured solution
# ----------------------------------------------------------------------------------------------
def cylinder_shape(radius):
    """Shape function that is 1 at the rod center and exactly 0 on the circular rod surface."""
    def shape(X, Y):
        value = 1.0 - (X**2 + Y**2) / radius**2
        d_dX = -2.0 * X / radius**2
        d_dY = -2.0 * Y / radius**2
        laplacian = np.full_like(value, -4.0 / radius**2)
        return value, d_dX, d_dY, laplacian
    return shape


def square_shape(half_width):
    """Shape function that is 1 at the rod center and exactly 0 on the square rod surface."""
    def shape(X, Y):
        factor_X = 1.0 - X**2 / half_width**2
        factor_Y = 1.0 - Y**2 / half_width**2
        value = factor_X * factor_Y
        d_dX = -2.0 * X / half_width**2 * factor_Y
        d_dY = -2.0 * Y / half_width**2 * factor_X
        laplacian = -2.0 / half_width**2 * (factor_X + factor_Y)
        return value, d_dX, d_dY, laplacian
    return shape


class ManufacturedSolution:
    """
    T_exact(x, y) = T_REFERENCE + (K_ROD / k(x, y)) * u(x, y)
    u(x, y)       = TEMPERATURE_AMPLITUDE * shape(x, y) * wave(x, y)

    shape is 0 on the rod surface so T_exact is continuous across the rod/water interface.
    The K_ROD / k factor makes the heat flux k*dT/dn continuous across it as well, so T_exact is a
    true solution of the heat equation with the jump in conductivity. With that factor k*T_exact is
    smooth, and the required source is the same smooth function in the rod and in the water:
        q = -div(k grad(T_exact)) = -K_ROD * laplacian(u)
    wave(x, y) = 1 + WAVE_AMPLITUDE * sin(WAVE_NUMBER*X) * sin(WAVE_NUMBER*Y) keeps the solution from being a
    low order polynomial, which the finite volume scheme could reproduce almost exactly.
    """

    def __init__(self, shape_function):
        self.shape_function = shape_function

    def _u_and_laplacian_of_u(self, x, y):
        X = x - DOMAIN_CENTER  # coordinates relative to the rod center
        Y = y - DOMAIN_CENTER
        shape, shape_d_dX, shape_d_dY, shape_laplacian = self.shape_function(X, Y)

        wave = 1.0 + WAVE_AMPLITUDE * np.sin(WAVE_NUMBER * X) * np.sin(WAVE_NUMBER * Y)
        wave_d_dX = WAVE_AMPLITUDE * WAVE_NUMBER * np.cos(WAVE_NUMBER * X) * np.sin(WAVE_NUMBER * Y)
        wave_d_dY = WAVE_AMPLITUDE * WAVE_NUMBER * np.sin(WAVE_NUMBER * X) * np.cos(WAVE_NUMBER * Y)
        wave_laplacian = -2.0 * WAVE_NUMBER**2 * (wave - 1.0)

        u = TEMPERATURE_AMPLITUDE * shape * wave
        # Product rule: laplacian(shape*wave) = wave*lap(shape) + 2*grad(shape).grad(wave) + shape*lap(wave)
        laplacian_of_u = TEMPERATURE_AMPLITUDE * (
            wave * shape_laplacian
            + 2.0 * (shape_d_dX * wave_d_dX + shape_d_dY * wave_d_dY)
            + shape * wave_laplacian
        )
        return u, laplacian_of_u

    def temperature(self, x, y, conductivity):
        """T_exact at (x, y) where the local conductivity is `conductivity` (rod or water)."""
        u, _ = self._u_and_laplacian_of_u(x, y)
        return T_REFERENCE + (K_ROD / conductivity) * u

    def source(self, x, y):
        """Volumetric source q that makes T_exact satisfy -div(k grad(T)) = q."""
        _, laplacian_of_u = self._u_and_laplacian_of_u(x, y)
        return -K_ROD * laplacian_of_u


# ----------------------------------------------------------------------------------------------
# Solver (same finite volume assembly as test_HT_solver_1D.py, with a face temperature that can vary)
# ----------------------------------------------------------------------------------------------
def solve_heat_conduction(conductivity, source, h, boundary_temperature):
    """
    Solve -div(k grad(T)) = source on an n x n grid of square cells of size h.

    Parameters:
    conductivity (ndarray): (n, n) conductivity of every cell.
    source (ndarray): (n, n) volumetric source at every cell center.
    h (float): cell size.
    boundary_temperature (callable): boundary_temperature(x_face, y_face, cell_conductivity) returns the
        Dirichlet temperature on the outer face(s) of boundary cells. x is the column direction, y the row direction.

    Returns:
    ndarray: (n, n) temperature of every cell.
    """
    n = conductivity.shape[0]
    domain_length = n * h
    cell_centers = (np.arange(n) + 0.5) * h  # same values along x (columns) and y (rows)
    conductivity_flat = conductivity.ravel(order='C')

    #Harmonic averaging of the conductivity at the faces between cells
    k_x_faces = 2.0 * (conductivity[:, :-1] * conductivity[:, 1:]) / (conductivity[:, :-1] + conductivity[:, 1:])
    k_y_faces = 2.0 * (conductivity[:-1, :] * conductivity[1:, :]) / (conductivity[:-1, :] + conductivity[1:, :])

    #cell_idx maps the 2D position (row, column) to the 1D unknown number
    cell_idx = np.arange(n * n).reshape(n, n)

    # Interior cells: all four neighbors exist
    inner_idx = cell_idx[1:-1, 1:-1].ravel()
    west_idx = cell_idx[1:-1, :-2].ravel()
    east_idx = cell_idx[1:-1, 2:].ravel()
    north_idx = cell_idx[:-2, 1:-1].ravel()
    south_idx = cell_idx[2:, 1:-1].ravel()

    a_W = k_x_faces[1:-1, :-1].ravel()
    a_E = k_x_faces[1:-1, 1:].ravel()
    a_N = k_y_faces[:-1, 1:-1].ravel()
    a_S = k_y_faces[1:, 1:-1].ravel()
    a_P = a_W + a_E + a_N + a_S  #Central coefficient, sum of the neighboring face conductivities

    #Boundary cells. Each group is
    #   (cell indices, [(neighbor indices, face coefficients) for each existing neighbor], [(x_face, y_face) for each missing neighbor])
    #where (x_face, y_face) are the coordinates of the outer face centers that carry the Dirichlet temperature.
    #Edge cells (excluding corners) are missing 1 neighbor
    north_edge = (cell_idx[0, 1:-1],
                  [(cell_idx[0, :-2], k_x_faces[0, :-1]), (cell_idx[0, 2:], k_x_faces[0, 1:]), (cell_idx[1, 1:-1], k_y_faces[0, 1:-1])],
                  [(cell_centers[1:-1], 0.0)])
    south_edge = (cell_idx[-1, 1:-1],
                  [(cell_idx[-1, :-2], k_x_faces[-1, :-1]), (cell_idx[-1, 2:], k_x_faces[-1, 1:]), (cell_idx[-2, 1:-1], k_y_faces[-1, 1:-1])],
                  [(cell_centers[1:-1], domain_length)])
    west_edge = (cell_idx[1:-1, 0],
                 [(cell_idx[:-2, 0], k_y_faces[:-1, 0]), (cell_idx[2:, 0], k_y_faces[1:, 0]), (cell_idx[1:-1, 1], k_x_faces[1:-1, 0])],
                 [(0.0, cell_centers[1:-1])])
    east_edge = (cell_idx[1:-1, -1],
                 [(cell_idx[:-2, -1], k_y_faces[:-1, -1]), (cell_idx[2:, -1], k_y_faces[1:, -1]), (cell_idx[1:-1, -2], k_x_faces[1:-1, -1])],
                 [(domain_length, cell_centers[1:-1])])
    #Corner cells (northwest, northeast, southwest, southeast) are missing 2 neighbors, 1 horizontal and 1 vertical
    corner_rows = np.array([0, 0, -1, -1])
    corner_cols = np.array([0, -1, 0, -1])
    existing_horizontal_cols = np.array([1, -2, 1, -2])  #column of the existing east/west neighbor
    existing_vertical_rows = np.array([1, 1, -2, -2])  #row of the existing north/south neighbor
    corners = (cell_idx[corner_rows, corner_cols],
               [(cell_idx[corner_rows, existing_horizontal_cols], k_x_faces[corner_rows, corner_cols]),
                (cell_idx[existing_vertical_rows, corner_cols], k_y_faces[corner_rows, corner_cols])],
               [(cell_centers[corner_cols], np.array([0.0, 0.0, domain_length, domain_length])),  #missing north/south neighbor
                (np.array([0.0, domain_length, 0.0, domain_length]), cell_centers[corner_rows])])  #missing west/east neighbor
    boundary_groups = [north_edge, south_edge, west_edge, east_edge, corners]

    #Concatenate triplets (row, col, value)
    rows = [inner_idx] * 5
    cols = [inner_idx, west_idx, east_idx, north_idx, south_idx]
    vals = [a_P, -a_W, -a_E, -a_N, -a_S]

    b = source.ravel(order='C') * h**2  #every cell is solved, so every cell has a source
    for group_idx, neighbors, boundary_faces in boundary_groups:
        #The boundary face is h/2 from the cell center, so its coefficient is k_cell * h / (h/2) = 2*k_cell
        a_B = 2.0 * conductivity_flat[group_idx]  #coefficient of one boundary face
        a_P_boundary = sum(a_nb for _, a_nb in neighbors) + len(boundary_faces) * a_B
        rows += [group_idx] * (1 + len(neighbors))
        cols += [group_idx] + [nb_idx for nb_idx, _ in neighbors]
        vals += [a_P_boundary] + [-a_nb for _, a_nb in neighbors]
        for x_face, y_face in boundary_faces:
            b[group_idx] += a_B * boundary_temperature(x_face, y_face, conductivity_flat[group_idx])

    A = csr_matrix((np.hstack(vals), (np.hstack(rows), np.hstack(cols))), shape=(n * n, n * n))
    return spsolve(A, b).reshape(n, n)


# ----------------------------------------------------------------------------------------------
# Test cases: each returns the mesh (0 = water, 1 = rod), the cell size, and the shape function of its rod
# ----------------------------------------------------------------------------------------------
def build_cylinder_case(N):
    rod_mesh, h = build_single_rod_mesh(n=N)
    return rod_mesh, h, cylinder_shape(ROD_DIAMETER / 2.0)


def build_square_case(N):
    rod_mesh, h = build_square_rod(n=N)
    #The 3.8 cm rod faces do not land on cell faces for these N, so the rod the mesh actually represents is slightly
    #wider. Use that width so the error measures the solver and not the (non-converging) rod width offset.
    rod_cells_across = rod_mesh[N // 2, :].sum()
    return rod_mesh, h, square_shape(rod_cells_across * h / 2.0)


def build_uniform_case(N):
    h = ROD_PITCH / N
    return np.ones((N, N), dtype=int), h, square_shape(ROD_PITCH / 2.0)  #no interface, shape is 0 on the domain edge


#Case name -> (mesh builder, name of the saved figure)
CASES = {
    "Cylindrical rod": (build_cylinder_case, "rod_convergence.png"),
    "Square rod": (build_square_case, "square_convergence.png"),
    "Uniform (all rod)": (build_uniform_case, "uniform_convergence.png"),
}
FIGURE_DIRECTORY = Path(__file__).resolve().parent


def run_case(build_case, N):
    """Solve one case at refinement N and return the L2 norm of (T_solver - T_exact)."""
    rod_mesh, h, shape_function = build_case(N)
    manufactured = ManufacturedSolution(shape_function)

    conductivity = create_thermoprop_dense_matrices(rod_mesh, ["thermal_conductivity"], THERMOPHYSICAL_PATH)[0]
    cell_centers = (np.arange(N) + 0.5) * h
    x_cell, y_cell = np.meshgrid(cell_centers, cell_centers)  #x varies along columns, y along rows

    source = manufactured.source(x_cell, y_cell)
    T_solver = solve_heat_conduction(conductivity, source, h, manufactured.temperature)
    T_exact = manufactured.temperature(x_cell, y_cell, conductivity)

    return np.sqrt(np.sum((T_solver - T_exact)**2) * h**2)  #L2 norm over the domain


def plot_convergence(case_name, N_values, l2_errors):
    N_values = np.asarray(N_values)
    l2_errors = np.asarray(l2_errors)
    n_cells = N_values**2  #total number of cells

    #Error scales as h^p and h ~ 1/N = (n_cells)^(-1/2), so p-th order is a slope of -p/2 against the number of cells
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(n_cells, l2_errors, "o-", label="L2 error")
    ax.loglog(n_cells, l2_errors[0] * (n_cells[0] / n_cells)**(1 / 2), "k--", linewidth=1, label="1st order")
    ax.loglog(n_cells, l2_errors[0] * (n_cells[0] / n_cells)**(2 / 2), "k:", linewidth=1, label="2nd order")
    ax.set_xticks(n_cells)
    ax.set_xticklabels(n_cells)
    ax.minorticks_off()
    ax.set_xlabel("N² (total number of cells, N = cells per side)")
    ax.set_ylabel("L2 error vs manufactured solution [K]")
    ax.set_title(case_name)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return fig


def main():
    figures = {}
    for case_name, (build_case, figure_name) in CASES.items():
        l2_errors = [run_case(build_case, N) for N in N_LIST]
        print(f"{case_name}:")
        for N, error in zip(N_LIST, l2_errors):
            print(f"    N = {N:4d}   L2 error = {error:.4e} K")
        figures[case_name] = plot_convergence(case_name, N_LIST, l2_errors)
        figures[case_name].savefig(FIGURE_DIRECTORY / figure_name, dpi=150)
    return figures


if __name__ == "__main__":
    main()
    plt.show()

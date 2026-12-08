import sys
from pathlib import Path

import h5py
from matplotlib import pyplot as plt
import numpy as np
import scipy.sparse as sps

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from meshing.mesh_builder import build_single_rod_mesh
from solvers.diffusion_setups import (
    build_F_array,
    build_LHS_array,
    perform_scaled_power_iteration,
)
from solvers.interpolator import MGXSInterpolator
from materials.mgxs_data.mgxs_reader import mgxs_cont
import re


def compare_openmc(N=10, TEMPERATURE=300):
    mgxs_folder = src_dir / "materials" / "mgxs_data" / "mgxs" / f"mgxs_{TEMPERATURE}K"
    ppm_pattern = re.compile(rf"^mgxs_{TEMPERATURE}K_(.+)ppm\.h5$")

    folder_ppms = []
    ppm_entries = []
    for mgxs_file in sorted(mgxs_folder.glob("*.h5")):
        match = ppm_pattern.match(mgxs_file.name)
        if match:
            ppm_text = match.group(1)
            try:
                mgxs_cont(TEMPERATURE, ppm_text, no_water=False)
            except (KeyError, FileNotFoundError):
                print(f"Skipping unusable MGXS file: {mgxs_file.name}")
                continue
            ppm_entries.append(ppm_text)
            folder_ppms.append(float(ppm_text))

    reference_path = (
        src_dir / "output" / "reference_data"
        / f"keffs_vs_ppms_{TEMPERATURE}K.h5"
    )
    with h5py.File(reference_path, "r") as file:
        reference_ppms = np.asarray(file["ppms"][:])
        reference_keffs = np.asarray(file["keff"][:])

    shared_ppm_entries = []
    shared_ppms = []
    shared_reference_keffs = []
    for ppm_text, ppm in zip(ppm_entries, folder_ppms):
        match = np.isclose(reference_ppms, ppm, rtol=1e-10, atol=1e-9)
        if np.any(match):
            shared_ppm_entries.append(ppm_text)
            shared_ppms.append(ppm)
            shared_reference_keffs.append(reference_keffs[np.flatnonzero(match)[0]])

    interpolator = MGXSInterpolator([TEMPERATURE], shared_ppm_entries)

    mat_id_array, h_cell = build_single_rod_mesh(n=N, quarter=False)
    rod_mask = mat_id_array == 1
    mgxs_index_array = np.arange(N * N).reshape(mat_id_array.shape)
    temperature_map = np.full(mat_id_array.shape, TEMPERATURE)
    computed_keffs = []

    for ppm_text, ppm in zip(shared_ppm_entries, shared_ppms):
        mgxs_list = interpolator.update_xs_by_temperature(
            temperature_map.ravel(order="C"),
            ppm_text,
            rod_mask.ravel(order="C"),
            water_temperature=TEMPERATURE,
            binning_tolerance=1,
        )
        G = len(mgxs_list[0][1])
        A = sps.block_array(
            build_LHS_array(mgxs_list, G, mgxs_index_array, N, h_cell),
            format="csr",
        )
        F = build_F_array(mgxs_list, G, mgxs_index_array, N, h_cell)
        k_eff, _, iterations = perform_scaled_power_iteration(
            A, F, G, N, max_iters=1000, k_0=1.0, tol=1e-6
        )
        computed_keffs.append(k_eff)
        print(f"ppm: {ppm:g}, k_eff: {k_eff:.8f}, iterations: {iterations}")

    shared_ppms = np.asarray(shared_ppms)
    computed_keffs = np.asarray(computed_keffs)
    shared_reference_keffs = np.asarray(shared_reference_keffs)

    computed_order = np.argsort(shared_ppms)
    fig, ax = plt.subplots()
    ax.plot(
        shared_ppms[computed_order],
        computed_keffs[computed_order],
        "o-",
        label=f"Diffusion (N={N})",
    )
    ax.plot(
        shared_ppms[computed_order],
        shared_reference_keffs[computed_order],
        "o-",
        label="OpenMC reference",
    )
    ax.set_xlabel("Boron concentration (ppm)")
    ax.set_ylabel("k_eff")
    ax.set_title(f"OpenMC Comparison at {TEMPERATURE} K")
    ax.grid()
    ax.legend()

    output_path = (
        src_dir / "output" / "reference_data"
        / f"openmc_comparison_{TEMPERATURE}K.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    relative_errors = (
        np.abs(computed_keffs - shared_reference_keffs)
        / shared_reference_keffs
    )
    average_relative_error = np.mean(relative_errors)
    print(f"Average relative error: {average_relative_error:.8e}")

    return shared_ppms, computed_keffs, output_path


if __name__ == "__main__":
    compare_openmc(N=75)

#%%
import numpy as np
import openmc
import openmc.mgxs as mgxs

from rag_groups import e_edges
#%%
# #moved to top for easy access
temperature = 300 # Temperature to tag the data with [K], also used to retrieve the cross section at said temperature 
is_borated = True
boron_ppm = 50000
#%%
###############################################################################
# Materials
###############################################################################

# U-ZrH fuel (approximate example composition, 20 wt% enriched)
fuel = openmc.Material(name='U-ZrH fuel')
fuel.set_density('g/cm3', 6.0)

fuel.add_nuclide('U235', 4.122e-3)
fuel.add_nuclide('U238', 1.628e-2)
fuel.add_element('Zr', 3.5e-2)
fuel.add_nuclide('H1', 6.0e-2)
fuel.add_s_alpha_beta('c_H_in_ZrH')

if not is_borated:
    # Light water reflector/moderator
    water = openmc.Material(name='Water')
    water.set_density('g/cm3', 0.997)
    water.add_nuclide('H1', 2.0)
    water.add_nuclide('O16', 1.0)
    water.add_s_alpha_beta('c_H_in_H2O')

if is_borated:
    # Borated Water
    water = openmc.model.borated_water(
        boron_ppm=boron_ppm,      # example value
        temperature=temperature,  # K
        pressure=0.1013     # MPa
    )
    water.name = 'Borated water'

materials = openmc.Materials([fuel, water])
materials.export_to_xml() 


#%%
###############################################################################
# Geometry
###############################################################################

# Fuel radius [cm]
fuel_radius = 0.5

# Half-pitch of square cell [cm]
pitch = 2.0

# Surfaces
fuel_cyl = openmc.ZCylinder(r=fuel_radius)

xmin = openmc.XPlane(x0=-pitch/2, boundary_type='reflective')
xmax = openmc.XPlane(x0= pitch/2, boundary_type='reflective')
ymin = openmc.YPlane(y0=-pitch/2, boundary_type='reflective')
ymax = openmc.YPlane(y0= pitch/2, boundary_type='reflective')

# Regions
fuel_region = -fuel_cyl
water_region = +fuel_cyl & +xmin & -xmax & +ymin & -ymax

# Cells
fuel_cell = openmc.Cell(name='fuel', region=fuel_region, fill=fuel)
water_cell = openmc.Cell(name='water', region=water_region, fill=water)

# Root universe
root_universe = openmc.Universe(cells=[fuel_cell, water_cell])
geometry = openmc.Geometry(root_universe)
geometry.export_to_xml()

#%%
###############################################################################
# Settings
###############################################################################

settings = openmc.Settings()
settings.batches = 50
settings.inactive = 10
settings.particles = 2000

# Source distributed over the whole box
bounds = [-pitch/2, -pitch/2, -1.0, pitch/2, pitch/2, 1.0]
settings.source = openmc.IndependentSource(
    space=openmc.stats.Box(bounds[:3], bounds[3:], only_fissionable=False)
)

settings.export_to_xml()

#%%
# Load or create your existing model geometry/materials/settings separately
geometry = openmc.Geometry.from_xml()
materials = openmc.Materials.from_xml()
settings = openmc.Settings.from_xml()

model = openmc.Model(geometry=geometry, materials=materials, settings=settings)

# Define group structure
groups = mgxs.EnergyGroups(group_edges=e_edges)

# Create MGXS library over materials (or cells / universes)
mgxs_lib = mgxs.Library(geometry)
mgxs_lib.energy_groups = groups
mgxs_lib.domain_type = 'material'
mgxs_lib.domains = list(geometry.get_all_materials().values())
mgxs_lib.by_nuclide = False
mgxs_lib.legendre_order = 0

# Minimal useful reaction set for generic export
mgxs_lib.mgxs_types = [
    'total',
    'absorption',
    'fission',
    'nu-fission',
    'chi',
    'nu-scatter matrix'
]

# Add tallies needed to compute MGXS
#mgxs_lib.check_library_for_openmc_mgxs()
mgxs_lib.build_library()

# Merge MGXS tallies into model tallies
model.tallies = openmc.Tallies()
mgxs_lib.add_to_tallies_file(model.tallies, merge=True)

# Export XML and run
model.export_to_xml()
openmc.run()

#%%
sp = openmc.StatePoint('statepoint.50.h5')  # adjust to your last batch file

mgxs_lib.load_from_statepoint(sp)
#mgxs_lib.build_hdf5_store(filename='mgxs.h5')
#%%
# Use the same energy groups already attached to mgxs_lib
groups = mgxs_lib.energy_groups

# Create OpenMC MG-mode library
mg_lib = openmc.MGXSLibrary(groups)

for domain in mgxs_lib.domains:
    # Name each XSdata after the domain
    name = getattr(domain, 'name', None)
    xsdata = openmc.XSdata(name=name, energy_groups=groups)
    xsdata.temperatures = [temperature]

    # Set scattering order if needed
    xsdata.order = mgxs_lib.legendre_order

    # ----- total -----
    total_mgxs = mgxs_lib.get_mgxs(domain, 'total')
    total = total_mgxs.get_xs(nuclides='sum')
    xsdata.set_total(total, temperature=temperature)

    # ----- absorption -----
    absorption_mgxs = mgxs_lib.get_mgxs(domain, 'absorption')
    absorption = absorption_mgxs.get_xs(nuclides='sum')
    xsdata.set_absorption(absorption, temperature=temperature)

    # ----- scatter matrix -----
    scatter_mgxs = mgxs_lib.get_mgxs(domain, 'nu-scatter matrix')
    scatter = scatter_mgxs.get_xs(nuclides='sum')

    # Depending on version, shape may need adjustment.
    # OpenMC XSdata expects [G, G, order+1]
    scatter = np.asarray(scatter)

    if scatter.ndim == 2:
        # Promote isotropic scattering to shape [G, G, 1]
        scatter = scatter[:, :, np.newaxis]

    xsdata.set_scatter_matrix(scatter, temperature=temperature)

    # ----- fission data, if present -----
    mgxs_types = set(mgxs_lib.mgxs_types)
    
    if 'nu-fission' in mgxs_types:
        nu_fission_mgxs = mgxs_lib.get_mgxs(domain, 'nu-fission')
        nu_fission = nu_fission_mgxs.get_xs(nuclides='sum')
        xsdata.set_nu_fission(nu_fission, temperature=temperature)

    if 'fission' in mgxs_types:
        fission_mgxs = mgxs_lib.get_mgxs(domain, 'fission')
        fission = fission_mgxs.get_xs(nuclides='sum', xs_type = 'macro')
        xsdata.set_fission(fission, temperature=temperature)

    if 'chi' in mgxs_types:
        chi_mgxs = mgxs_lib.get_mgxs(domain, 'chi')
        chi = chi_mgxs.get_xs(nuclides='sum', xs_type = 'macro')
        xsdata.set_chi(chi, temperature=temperature)

    # Add to library
    mg_lib.add_xsdata(xsdata)

# Export full OpenMC MG library with groups + temperature metadata
if not is_borated:
    mg_lib.export_to_hdf5(f'mgxs/mgxs_{temperature}K.h5')
if is_borated:
    mg_lib.export_to_hdf5(f'mgxs/mgxs_{temperature}K_{boron_ppm}ppm.h5')
# %%

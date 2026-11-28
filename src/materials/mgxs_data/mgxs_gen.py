import numpy as np
import openmc
import openmc.mgxs as mgxs
from pathlib import Path
def fuel_comp_calc(wt_235 = 0.2):
    """takes the weight fraction of 235 in the U-ZrH fuel and returns the composition of the whole fuel"""
    M_235 = 235.043923
    M_238 = 238.050783
    atom_235 = (wt_235/M_235)/((wt_235/M_235)+((1-wt_235)/M_238))
    comp = {}
    comp['U235'] = 1*atom_235 #base composition is 1U 1Zr 1.6-1.74H
    comp['U238'] = 1*(1-atom_235)
    comp['Zr'] = 1
    comp['H'] = 1.6 #1.6 H to Zr ratio from https://www.nrc.gov/docs/ML1211/ML12110A116.pdf
    return comp

def mgxs_gen(energy_edges, fuel_temperature = 300, is_borated = True, boron_ppm = 500, wt_235 = 0.2, to_file = True, water_temperature = 300, num_delay = 6):
    """Exports mgxs of U-ZrH and borated water at a given temperature and boron concentration,\n all files are written to a folder named mgxs_[fuel_temperature]K with a file name mgxs_[fuel_temperature]K_[boron_ppm]ppm.h5\n\n
    energy_edges: edges of the energy groups, must be provided;\n 
    temperature: Kelvin, controls the temperature of the fuel and water that the cross sections are given at, if given temperature is not on the built-in library points, interpolation is used;\n
    is_borated: determines whether the class 'openmc.model.borated_water' should be used, recommended to leave at True and use 0 ppm if wanting unborated water, for consistency;\n
    boron_ppm: ppm of boron dissolved in the water"""
    ###############################################################################
    # Materials
    ###############################################################################

    # U-ZrH fuel
    fuel_comp = fuel_comp_calc(wt_235)
    fuel = openmc.Material(name='U-ZrH fuel', temperature = fuel_temperature)
    fuel.set_density('g/cm3', 6.55)

    fuel.add_nuclide('U235', fuel_comp['U235'])
    fuel.add_nuclide('U238', fuel_comp['U238'])
    fuel.add_element('Zr', fuel_comp['Zr'])
    fuel.add_nuclide('H1', fuel_comp['H']) #nuclide is used because hydrogen is considered a moderator, I think
    fuel.add_s_alpha_beta('c_H_in_ZrH') #since hydrogen is a moderator

    if not is_borated:
        # Light water reflector/moderator
        water = openmc.Material(name='Water')
        water.set_density('g/cm3', 0.9965)
        water.add_nuclide('H1', 2.0)
        water.add_nuclide('O16', 1.0)
        water.add_s_alpha_beta('c_H_in_H2O')

    if is_borated:
        # Borated Water
        water = openmc.model.borated_water(
            boron_ppm=boron_ppm,
            temperature=water_temperature,  # K, want to use a fixed temperature for this project
            pressure=0.1013     # MPa
        )
        water.name = 'Borated water'

    materials = openmc.Materials([fuel, water])
    materials.export_to_xml() 

    ###############################################################################
    # Geometry
    ###############################################################################

    # Fuel radius [cm]
    fuel_radius = 1.9 #38 mm (3.8 cm) diameter

    # Half-pitch of square cell [cm]
    pitch = fuel_radius * 2 * 1.22 #P/D ratio of 1.22

    # Surfaces
    fuel_cyl = openmc.ZCylinder(r=fuel_radius)

    xmin = openmc.XPlane(x0=-pitch/2, boundary_type='reflective') #square with pitch as side length, simulates one rod surrounded by others due to reflective boundary, reflec also needed to not have a purely fast spectrum
    xmax = openmc.XPlane(x0= pitch/2, boundary_type='reflective')
    ymin = openmc.YPlane(y0=-pitch/2, boundary_type='reflective')
    ymax = openmc.YPlane(y0= pitch/2, boundary_type='reflective')

    # Regions
    fuel_region = -fuel_cyl #inside fuel cyliner surface
    water_region = +fuel_cyl & +xmin & -xmax & +ymin & -ymax #water is outside fuel cylinder but inside the outer box formed by the plane intersections

    # Cells
    fuel_cell = openmc.Cell(name='fuel', region=fuel_region, fill=fuel)
    water_cell = openmc.Cell(name='water', region=water_region, fill=water)

    # Root universe
    root_universe = openmc.Universe(cells=[fuel_cell, water_cell])
    geometry = openmc.Geometry(root_universe)
    geometry.export_to_xml()


    ###############################################################################
    # Settings
    ###############################################################################

    settings = openmc.Settings()
    settings.batches = 50
    settings.inactive = 10
    settings.particles = 2000
    settings.temperature = {'default':300.0,'method':'interpolation'} #allows for interpolation to occur when no nearby temp values exist for the mgxs

    # Box source with uniform internal distribution, means that with large bounds need many particles for fission sites to occur
    bounds = [-pitch/2, -pitch/2, -1.0/10., pitch/2, pitch/2, 1.0/10] #fills pitch in x and y but z needs to be set manually, first is lower left location, second is upper right location
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(bounds[:3], bounds[3:], only_fissionable=False)
    )

    settings.export_to_xml()


    # Load or create your existing model geometry/materials/settings separately
    geometry = openmc.Geometry.from_xml()
    materials = openmc.Materials.from_xml()
    settings = openmc.Settings.from_xml()

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings)

    # Define group structure
    groups = mgxs.EnergyGroups(group_edges=energy_edges)

    # Create MGXS library over materials (or cells / universes)
    mgxs_lib = mgxs.Library(geometry)
    mgxs_lib.energy_groups = groups
    mgxs_lib.domain_type = 'material'
    mgxs_lib.domains = list(geometry.get_all_materials().values())
    mgxs_lib.by_nuclide = False
    mgxs_lib.legendre_order = 0
    mgxs_lib.correction = None #disable transport (P0) correction (causes negatives in the scattering matrix)
    mgxs_lib.num_delayed_groups = num_delay

    # Minimal useful reaction set for generic export
    mgxs_lib.mgxs_types = [
        'total',
        'absorption',
        'fission',
        'nu-fission',
        'chi',
        'nu-scatter matrix',
        'chi-delayed',
        'decay-rate',
        'inverse-velocity',
        'beta'
    ]

    # Add tallies needed to compute MGXS
    mgxs_lib.build_library()

    # Merge MGXS tallies into model tallies
    model.tallies = openmc.Tallies()
    mgxs_lib.add_to_tallies_file(model.tallies, merge=True)

    # Export XML and run
    model.export_to_xml()
    openmc.run()


    sp = openmc.StatePoint('statepoint.50.h5')  # adjust to your last batch file

    if to_file: #added this condition to avoid bombing computer for no reason with large searches

        mgxs_lib.load_from_statepoint(sp)

        # Use the same energy groups already attached to mgxs_lib
        groups = mgxs_lib.energy_groups

        # Create OpenMC MG-mode library
        mg_lib = openmc.MGXSLibrary(groups)

        for domain in mgxs_lib.domains:
            # Name each XSdata after the domain
            name = getattr(domain, 'name', None)
            temperature = getattr(domain, 'temperature', None)
            xsdata = openmc.XSdata(name=name, energy_groups=groups)
            xsdata.temperatures = [temperature]
            xsdata.num_delayed_groups = num_delay 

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

            # ----- flux weightes inverse speed for use in kinetics -------
            ispeed_xs = mgxs_lib.get_mgxs(domain, 'inverse-velocity')
            ispeed = ispeed_xs.get_xs(nuclides='sum')
            xsdata.set_inverse_velocity(ispeed, temperature=temperature)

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

            if 'chi-delayed' in mgxs_types:
                chi_d_mgxs = mgxs_lib.get_mgxs(domain, 'chi-delayed')
                chi_d = chi_d_mgxs.get_xs(nuclides='sum', xs_type = 'macro')
                xsdata.set_chi_delayed(chi_d, temperature=temperature)

            if 'decay-rate' in mgxs_types: #used to verify order of other delayed info. Matches order with Lamdas in 2D precursor, values differ by about 7%
               dcr_mgxs = mgxs_lib.get_mgxs(domain, 'decay-rate')
               dcr = dcr_mgxs.get_xs(nuclides='sum', xs_type = 'macro')
               xsdata.set_decay_rate(dcr, temperature=temperature)

            if 'beta' in mgxs_types:
                beta_mgxs = mgxs_lib.get_mgxs(domain, 'beta')
                beta = beta_mgxs.get_xs(nuclides='sum', xs_type = 'macro')
                xsdata.set_beta(beta, temperature=temperature)
            
            # Add to library
            mg_lib.add_xsdata(xsdata)

        # Export full OpenMC MG library with groups + temperature metadata
        folder_path = Path(f'mgxs/mgxs_{fuel_temperature}K')
        if not folder_path.exists():
            folder_path.mkdir(parents=True, exist_ok=True)

        if not is_borated:
            mg_lib.export_to_hdf5(f'mgxs/mgxs_{fuel_temperature}K/mgxs_{fuel_temperature}K.h5')
        if is_borated:
            mg_lib.export_to_hdf5(f'mgxs/mgxs_{fuel_temperature}K/mgxs_{fuel_temperature}K_{boron_ppm}ppm.h5')

    k_eff = sp.keff.nominal_value #for use in criticality search

    sp.close()

    return k_eff
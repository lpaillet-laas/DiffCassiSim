import os
import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

import sys
sys.path.append("../")
import diffoptics as do

import time
import datetime
import yaml

import cProfile
from CASSI_class import *
from matplotlib import cm

from opticalglass.glassfactory import get_glass_catalog
from glass_catalog_process import create_mega_catalog

import argparse

# initialize a lens
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
save_dir = './render_pattern_demo/'

d_R_lens = 12.                                   # 1/2*Height of the lenses (in mm)
d_R_prism = 12.0                                    # 1/2*Height of the prism (in mm)
angle = 53.4/2                                      # Angle of the prism

d_H = d_R_prism*2                                   # Height of the prism
d_prism_length = 2*d_H*np.tan(angle*np.pi/180)      # Length of the prism

d_F = 50.0                                        # Focal length of the lens

objective_lens_setup = [{'type': 'ThinLens',
                 'params': {
                     'f': d_F,
                 },
                 'd': d_F,
                 'R': d_R_lens,
                }]

objective_lens_materials = ['air', 'air']

aperture_setup = [{'type': 'Aperture',
                   'params':{},
                   'd': 0.,
                   'R': d_R_lens,
                   'is_square': False}]

aperture_materials = ['air', 'air']

angle1 = 5.1 
angle2 = 29.238 - angle1
angle3 = 2*23.930 - angle2
angle4 = 29.238 - angle3

d_prism_length = d_R_prism*(np.tan(angle1*np.pi/180) + 2*np.tan(angle2*np.pi/180) + 2*np.tan(angle3*np.pi/180) + np.tan(angle4*np.pi/180)).item()      # Length of the prism

amici_prism_setup = [{'type': 'XYPolynomial',
                        'params': { 'J':1,
                                'ai': [0,0,-np.tan(angle1*np.pi/180).item()],
                            },
                        'd': 0.,
                        'R': d_R_prism,
                        'is_square': True
                    },
                    {'type': 'XYPolynomial',
                        'params': { 'J':1,
                                'ai': [0,0,np.tan(angle2*np.pi/180).item()],
                            },
                        'd': d_R_prism*(np.tan(angle2*np.pi/180) + np.abs(np.tan(angle1*np.pi/180))).item(),
                        'R': d_R_prism,
                        'is_square': True
                    },
                    {'type': 'XYPolynomial',
                        'params': { 'J':1,
                                'ai': [0,0,-np.tan(angle3*np.pi/180).item()],
                            },
                        'd': d_R_prism*(np.tan(angle2*np.pi/180) + np.abs(np.tan(angle3*np.pi/180))).item(),
                        'R': d_R_prism,
                        'is_square': True
                    },
                    {'type': 'XYPolynomial',
                        'params': { 'J':1,
                                'ai': [0,0,np.tan(angle4*np.pi/180).item()],
                            },
                        'd': d_R_prism*(np.tan(angle3*np.pi/180)+np.tan(angle4*np.pi/180)).item(),
                        'R': d_R_prism,
                        'is_square': True
                    }]

print(amici_prism_setup)

#amici_prism_materials = ['air', 'N-SK2', 'N-SF10', 'N-SK2', 'air']
amici_prism_materials = ['air', 'h-zk9b', 'h-zf13gt', 'h-zk9b', 'air']

# For f=25
amici_prism_materials = ['air', 'h-lak52', 'h-zlaf90', 'h-lak52', 'air']

relay_lens1_setup = [{'type': 'ThinLens',
                 'params': {
                     'f': d_F,
                 },
                 'd': 0.,
                 'R': d_R_lens,
                }]

relay_lens1_materials = ['air', 'air']

parameters_break = [{'type': 'XYPolynomial',
                        'params': { 'J':1,
                                'ai': [0,0,0],
                            },
                        'd': 10.0,
                        'R': (d_F-10.)*np.arctan2(d_R_lens, d_F).item(),
                        'is_square': True
                    },
                    {'type': 'XYPolynomial',
                        'params': { 'J':1,
                                'ai': [0,0,0],
                            },
                        'd': 0.0,
                        'R': (d_F-10.)*np.arctan2(d_R_lens, d_F).item(),
                        'is_square': True
                    }]

parameters_break_materials = ['air', 'air', 'air']

angle_misalign_prism = 0.0
d_tilt_angle_final = 5.100 - angle4
d_tilt_angle_final += 0.404
#d_tilt_angle_final = 0.409 - d_tilt_angle_final

d_shift_value_x = -0.0353 - 0.0015
d_shift_value_y = 0.0
if __name__ == '__main__':

    #usecase is a string defining the example to run among the following:
    # - 'spot': Plot the spot diagram for the lens group.
    # - 'render_mapping': Render the acquisition and then use the mapping to create the 3D estimation.
    # - 'spot_compare_zemax': Compare the spot diagram with Zemax.
    # - 'mapping': Create the mapping cube for the system.
    # - 'compare_positions_trace': Plot the path of the rays coming from different positions in the object plane for a given wavelength.
    # - 'compare_wavelength_trace': Plot the path of the rays coming from different (or only one) positions in the object plane for several wavelengths.
    # - 'render': Render the acquisition for a given scene.
    # - 'render_lots': Render the acquisition for a given scene with different number of rays.
    # - 'save_pos_render': Save the positions on the detector of traced rays from the scene.
    # - 'save_pos_render_all': Save the positions on the detector of traced rays from the scene, with another method.
    # - 'get_dispersion': Get the dispersion of the system and some tests.
    # - 'psf': Plot the PSF for the lens group.
    # - 'psf_line': Plot the PSF for the lens group for a line of sources.
    # - 'optimize_adam_psf_zemax': Automatically optimize the distance of the sensor and the angle of the system to match Zemax system
    # - 'optimize_psf_zemax': Manually optimize the distance of the sensor and the angle of the system to match Zemax system.
    # - 'compare_psf_zemax': Compare the PSF of the system with Zemax.

    parser = argparse.ArgumentParser(description='Run a specific use case for the CASSI system.')
    parser.add_argument('--usecase', type=str, default='optimize', help='Use case to run: psf, mapping, render, trace_through, optimize')
    args = parser.parse_args()
    

    usecase = 'trace_through'
    usecase = 'optimize'

    usecase = args.usecase

    oversample = 1

    d_objective_aperture = 10.
    d_aperture_prism = 2.
    d_prism_relay1 = 10.
    
    d_last_surface_distance = d_F + d_objective_aperture + d_aperture_prism + d_prism_length + d_prism_relay1

    optimized_lens_shift = 0. #0.2 + 0.165
    list_d_sensor = [d_objective_aperture + d_aperture_prism + d_prism_relay1 + d_prism_length + d_F,
                     d_aperture_prism + d_prism_relay1 + d_prism_length + d_F,
                     d_prism_relay1 + d_prism_length + d_F,
                     d_F + optimized_lens_shift,
                     d_F + optimized_lens_shift]
    list_r_last = [d_R_prism, d_R_prism, d_R_prism, d_R_prism, d_R_prism]

    list_film_size = [[1920, 1200] for i in range(5)] # Pixel x, Pixel y
    list_pixel_size = [5.86e-3]*5
    list_theta_y = [0., 0., 0., 0., d_tilt_angle_final]
    list_theta_x = [0., 0., 0., 0., 0.]
    list_theta_z = [0., 0., 0., 0., 0.]
    list_origin = [None, [0., 0., d_F + d_objective_aperture], [0., 0., d_F+d_objective_aperture+d_aperture_prism],[0.,0.,d_last_surface_distance], [0., 0., d_last_surface_distance]]
    list_shift = [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [d_shift_value_x,d_shift_value_y,0.]]
    system_wavelengths = torch.linspace(450, 650, 28*oversample)

    lens_group = HSSystem(list_systems_surfaces=[objective_lens_setup, aperture_setup, amici_prism_setup, relay_lens1_setup, parameters_break], list_systems_materials=[objective_lens_materials, aperture_materials, amici_prism_materials, relay_lens1_materials, parameters_break_materials],
                        list_d_sensor=list_d_sensor, list_r_last=list_r_last, list_film_size=list_film_size, list_pixel_size=list_pixel_size,
                        list_theta_y=list_theta_y, list_theta_x=list_theta_x, list_theta_z=list_theta_z,
                        list_origin=list_origin, list_shift=list_shift,
                        wavelengths = system_wavelengths,
                        device=device, save_dir=None)
    
    # lens_group.plot_setup2D()

    # pl = lens_group.plot_setup3D(with_sensor = False, show = False)

    # list_source_pos = [torch.tensor([0., 0.])]
    # N = 3
    # wavelengths = torch.tensor([450., 520.0, 650.])
    # colors = 'rgb'
    # max_angle = 0.20*180/np.pi

    # pl = lens_group.compare_wavelength_trace_3D(N, list_source_pos, max_angle, wavelengths, linewidth = 1, plotter = pl, colors = colors, show = True)

    

    if usecase == 'psf':
        """
        Plot the PSF for the lens group.
        """
        N = 58 # Number of hexapolar circles
        nb_ray = 1 + 3*N*(N-1) # Hexapolar number of rays based on N
        print(f"Nb rays: {nb_ray}")
        max_angle = 0.05*180/np.pi
        max_angle = 0.20*180/np.pi
        wavelength = 520.0

        line_pos, col_pos = 0., 0.
        source_pos = torch.tensor([[col_pos, line_pos], [4.8, 0.], [0., 4.8], [4.8, 4.8]])
        #source_pos = torch.tensor([col_pos, line_pos])

        ps = lens_group.plot_psf(N, source_pos, max_angle, wavelength, show_rays = False, show_res = False)

    elif usecase == 'mapping':
        wavelengths = torch.tensor([450, 520, 650])

        ps = lens_group.plot_spot_less_points(9, 10*1e-3, wavelengths = wavelengths)
    
    elif usecase == 'render':
        texture = torch.zeros((256, 256, 3), dtype=torch.float32)
        texture[36:200, 153-10:153+10, :] = 1
        texture[160-10:160+10, 153+5:153+50, :] = 1
        texture[36:36+30, 153+5:153+100, :] = 1

        z0 = None
        #z0 = torch.tensor([lens_group.system[-1].d_sensor*torch.cos(lens_group.system[-1].theta_y*np.pi/180).item() + lens_group.system[-1].origin[-1] + lens_group.system[-1].shift[-1]]).cpu().detach().item()
        wavelengths = torch.tensor([450., 520., 650.]) # Wavelengths in nm
        nb_rays = 1

        image = lens_group.render(wavelengths, nb_rays, z0, texture=texture, numerical_aperture=0.05, plot=True)

    elif usecase == 'trace_through':
        """
        Trace rays through the system.
        """
        wavelengths = torch.tensor([450., 520., 650.])

        d = torch.stack([torch.tensor([0.]), torch.tensor([0.]), torch.tensor([1.])], dim = -1)

        d = torch.zeros((1,3))
        d[0,-1] = 1
        d = d.repeat(2, 1)

        line_pos, col_pos = 0., 0.

        source_pos = torch.tensor([col_pos, line_pos])

        max_angle = 0.05
        N = 1

        rays = []

        lens_group.system = lens_group.system[:-1]
        
        for wavelength in wavelengths:
            rays.append(lens_group.trace_through_system(N, source_pos, max_angle, angles = None, wavelength = wavelength, d=d))
        print("Origins: ", [ray.o[0] for ray in rays])
        print("Directions: ", [ray.d[0] for ray in rays])
        dispersion_angle = torch.atan2(rays[0].d[0][0], rays[0].d[0][2]) - torch.atan2(rays[2].d[0][0], rays[2].d[0][2])
        print("Dispersion angle: ", dispersion_angle*180/np.pi)

        pos0 = rays[0](torch.tensor([50.]))
        pos2 = rays[2](torch.tensor([50.]))

        print("Delta x: ", pos0[0][0] - pos2[0][0])

        disp_angle_last = torch.atan2(rays[2].d[0][0], rays[2].d[0][2]) - torch.atan2(torch.tensor([0.]), torch.tensor([1.]))
        delta_last = pos2[0][0] - rays[2].o[0][0]

        print("Dispersion angle last: ", disp_angle_last*180/np.pi)
        print("Delta last: ", delta_last) # Equals disp_angle_last*50

    elif usecase == 'optimize':
        glass_catalog_names = ['Schott']
        glass_catalog_names = ['CDGM']

        glass_catalog = create_mega_catalog(glass_catalog_names)

        former_glass_catalog = {#"vacuum":     [1.,       np.inf],
            #"air":        [1.000293, np.inf],
            #"air":        [1., np.inf],
            #"occluder":   [1.,       np.inf]
            }
        
        for i in range(len(glass_catalog)):
            name = glass_catalog.index[i]
            if name not in former_glass_catalog:
                nd = glass_catalog.loc[name, 'nd']
                vd = glass_catalog.loc[name, 'vd']
                sellmeier_coefs = glass_catalog.loc[name, 'Sellmeier Coefficients']
                # Add to former catalog
                former_glass_catalog[name.lower()] = [nd, vd] + list(sellmeier_coefs)
        

        import json
        for lens in lens_group.system:
            for i in range(len(lens.materials)):
                mat = lens.materials[i]
                mat.MATERIAL_TABLE = former_glass_catalog
                if mat.name != 'air' and mat.name != 'vacuum':
                    mat.name = 'other'
                if not os.path.exists("./results_optim"):
                    os.makedirs("./results_optim")
                with open(f"./results_optim/glass_catalog.json", 'w') as f:
                    json.dump(former_glass_catalog, f, indent=4)

        
        
        angle1optim = torch.tensor([5.1], device=device, requires_grad = True)  # Initial angle for optimization
        angle2optim = torch.tensor([29.238], device=device, requires_grad = True)
        angle3optim = torch.tensor([23.930], device=device, requires_grad = True)

        # For f = 50
        params = {'angle1': 29.238, 'angle2': 23.930, 'mat1_name': 'other', 'mat2_name': 'other', 'mat3_name': 'other', 'mat1_n': torch.tensor([1.60738], requires_grad=True, device=device), 'mat1_V': torch.tensor([56.65], requires_grad=True, device=device), 'mat2_n': torch.tensor([1.72828], requires_grad=True, device=device), 'mat2_V': torch.tensor([28.53], requires_grad=True, device=device), 'mat3_n': torch.tensor([1.60738], requires_grad=True, device=device), 'mat3_V': torch.tensor([56.65], requires_grad=True, device=device)}
    
        # For f = 16
        #params = {'angle1': 31.349193572998047, 'angle2': 22.87980842590332, 'mat1_name': 'other', 'mat1_n': torch.tensor([1.6400], requires_grad=True), 'mat2_name': 'other', 'mat1_V': torch.tensor([60.2013], requires_grad=True), 'mat2_n': torch.tensor([1.9229], requires_grad=True), 'mat2_V': torch.tensor([20.8801], requires_grad=True), 'mat3_name': 'other', 'mat3_n': torch.tensor([1.6400], requires_grad=True), 'mat3_V': torch.tensor([60.2013], requires_grad=True)}

        def set_parameters(lens_group, params):
            if params is not None:
                if params['mat1_name'] != 'other':
                    lens_group.system[2].materials[1].name = params['mat1_name']
                    lens_group.system[2].materials[2].name = params['mat2_name']
                    lens_group.system[2].materials[3].name = params['mat3_name']

                    lens_group.system[2].materials[1].A, lens_group.system[2].materials[1].B = lens_group.system[2].materials[1]._lookup_material()
                    lens_group.system[2].materials[2].A, lens_group.system[2].materials[2].B = lens_group.system[2].materials[2]._lookup_material()
                    lens_group.system[2].materials[3].A, lens_group.system[2].materials[3].B = lens_group.system[2].materials[3]._lookup_material()
                else:
                    lens_group.system[2].materials[1].n = params['mat1_n']
                    lens_group.system[2].materials[1].V = params['mat1_V']

                    lens_group.system[2].materials[2].n = params['mat2_n']
                    lens_group.system[2].materials[2].V = params['mat2_V']

                    lens_group.system[2].materials[3].n = params['mat3_n']
                    lens_group.system[2].materials[3].V = params['mat3_V']

                    from cost_function_optics import nV_to_AB
                    lens_group.system[2].materials[1].A, lens_group.system[2].materials[1].B = nV_to_AB(lens_group.system[2].materials[1].n, lens_group.system[2].materials[1].V)
                    lens_group.system[2].materials[2].A, lens_group.system[2].materials[2].B = nV_to_AB(lens_group.system[2].materials[2].n, lens_group.system[2].materials[2].V)
                    lens_group.system[2].materials[3].A, lens_group.system[2].materials[3].B = nV_to_AB(lens_group.system[2].materials[3].n, lens_group.system[2].materials[3].V)

                for lens in lens_group.system:
                    for i in range(len(lens.materials)):
                        mat = lens.materials[i]
                        mat.MATERIAL_TABLE = former_glass_catalog
                        if mat.name != 'air' and mat.name != 'vacuum':
                            mat.name = 'other'

                if 'angle3' in params:
                    angle1optim = torch.tensor([params['angle1']], device=device, requires_grad = True)  # Initial angle for optimization
                    angle2optim = torch.tensor([params['angle2']], device=device, requires_grad = True)
                    angle3optim = torch.tensor([params['angle3']], device=device, requires_grad = True)
                else:
                    angle2optim = torch.tensor([params['angle1']], device=device, requires_grad = True)
                    angle3optim = torch.tensor([params['angle2']], device=device, requires_grad = True)

            if params is not None and ('angle3' in params):
                angle1 = angle1optim
            else:
                angle1 = angle2optim - angle3optim
                angle1optim = 0.
            angle2 = angle2optim - angle1
            angle3 = 2*angle3optim - angle2
            angle4 = angle2optim - angle3

            R_prism = lens_group.system[2].surfaces[0].r

            lens_group.system[2].surfaces[0].ai[2] = -torch.tan(angle1*np.pi/180)

            lens_group.system[2].surfaces[1].ai[2] = torch.tan(angle2*np.pi/180)
            lens_group.system[2].surfaces[1].d = R_prism*(torch.tan(angle2*np.pi/180) + torch.abs(torch.tan(angle1*np.pi/180)))

            lens_group.system[2].surfaces[2].ai[2] = -torch.tan(angle3*np.pi/180)
            lens_group.system[2].surfaces[2].d = lens_group.system[2].surfaces[1].d + R_prism*(torch.tan(angle2*np.pi/180) + torch.abs(torch.tan(angle3*np.pi/180)))

            lens_group.system[2].surfaces[3].ai[2] = torch.tan(angle4*np.pi/180)
            lens_group.system[2].surfaces[3].d = lens_group.system[2].surfaces[2].d + R_prism*(torch.tan(angle3*np.pi/180) + torch.tan(angle4*np.pi/180))


            lens_group.system[2].materials[1].n = torch.tensor([lens_group.system[2].materials[1].n], device=device, requires_grad = True, dtype=torch.float32) if not isinstance(lens_group.system[2].materials[1].n, torch.Tensor) else lens_group.system[2].materials[1].n.to(device)
            lens_group.system[2].materials[1].V = torch.tensor([lens_group.system[2].materials[1].V], device=device, requires_grad = True, dtype=torch.float32) if not isinstance(lens_group.system[2].materials[1].V, torch.Tensor) else lens_group.system[2].materials[1].V.to(device)

            lens_group.system[2].materials[2].n = torch.tensor([lens_group.system[2].materials[2].n], device=device, requires_grad = True, dtype=torch.float32) if not isinstance(lens_group.system[2].materials[2].n, torch.Tensor) else lens_group.system[2].materials[2].n.to(device)
            lens_group.system[2].materials[2].V = torch.tensor([lens_group.system[2].materials[2].V], device=device, requires_grad = True, dtype=torch.float32) if not isinstance(lens_group.system[2].materials[2].V, torch.Tensor) else lens_group.system[2].materials[2].V.to(device)

            lens_group.system[2].materials[3].n = torch.tensor([lens_group.system[2].materials[3].n], device=device, requires_grad = True, dtype=torch.float32) if not isinstance(lens_group.system[2].materials[3].n, torch.Tensor) else lens_group.system[2].materials[3].n.to(device)
            lens_group.system[2].materials[3].V = torch.tensor([lens_group.system[2].materials[3].V], device=device, requires_grad = True, dtype=torch.float32) if not isinstance(lens_group.system[2].materials[3].V, torch.Tensor) else lens_group.system[2].materials[3].V.to(device)
            return lens_group, angle1optim, angle2optim, angle3optim

        lens_group, angle1optim, angle2optim, angle3optim = set_parameters(lens_group, params)

        num_iterations = 300
        target_pixels = 300
        target_dispersion_angle = np.arctan(target_pixels*lens_group.system[0].pixel_size/d_F) * 180/np.pi#3.0
        patience = 300
        central_wavelength = 520.0
        central_wavelength = [405., 450., 520., 532., 593., 632.8, 635., 639., 650., 660., 670., 780., 808., 830., 980.]

        from cost_function_optics import glass_catalog_nV_to_AB, optimize_step, glass_catalog_extract_nV, nV_to_AB

        #AB_values, names_catalog = glass_catalog_nV_to_AB(lens_group)
        nV_values, names_catalog = glass_catalog_extract_nV(lens_group)
        filter = torch.logical_and((nV_values[:,0] > 1.0004), (nV_values[:,1] < 10e10))
        nV_values, names_catalog = nV_values[filter], [name for name, keep in zip(names_catalog, filter) if keep]
        nV_values = nV_values.to(device)


        

        lens_group.system = lens_group.system[:-1]

        fake_cassi = HSSystem(list_systems_surfaces=[objective_lens_setup, aperture_setup, amici_prism_setup, relay_lens1_setup, parameters_break], list_systems_materials=[objective_lens_materials, aperture_materials, amici_prism_materials, relay_lens1_materials, parameters_break_materials],
                        list_d_sensor=list_d_sensor, list_r_last=list_r_last, list_film_size=list_film_size, list_pixel_size=list_pixel_size,
                        list_theta_y=list_theta_y, list_theta_x=list_theta_x, list_theta_z=list_theta_z,
                        list_origin=list_origin, list_shift=list_shift,
                        wavelengths = system_wavelengths,
                        device=device, save_dir=None)
        
        for lens in fake_cassi.system:
            for i in range(len(lens.materials)):
                mat = lens.materials[i]
                mat.MATERIAL_TABLE = former_glass_catalog
                if mat.name != 'air' and mat.name != 'vacuum':
                    mat.name = 'other'
        fake_cassi.system = fake_cassi.system[:-1]

        filename = f"./results_optim/optim_f{d_F}_{datetime.datetime.now().strftime('%Y-%m-%d_%H:%M:%S')}.log"

        cassi_system = lens_group

        optim_params = {
            'angle1': angle1optim, 'angle2': angle2optim, 'angle3': angle3optim, 'mat1_A': lens_group.system[2].materials[1].A, 'mat1_B': lens_group.system[2].materials[1].B, 'mat2_A': lens_group.system[2].materials[2].A, 'mat2_B': lens_group.system[2].materials[2].B, 'mat3_A': lens_group.system[2].materials[3].A, 'mat3_B': lens_group.system[2].materials[3].B
        }

        #angle_params = [angle1optim, angle2optim, angle3optim]
        angle_params = [angle2optim, angle3optim]
        # mat_params = [lens_group.system[2].materials[1].A, lens_group.system[2].materials[1].B, 
        #               lens_group.system[2].materials[2].A, lens_group.system[2].materials[2].B, 
        #               lens_group.system[2].materials[3].A, lens_group.system[2].materials[3].B]
        
        mat_params = [lens_group.system[2].materials[1].n, lens_group.system[2].materials[1].V,
                    lens_group.system[2].materials[2].n, lens_group.system[2].materials[2].V,
                    lens_group.system[2].materials[3].n, lens_group.system[2].materials[3].V]
        
        optim_params = [
            {'params': angle_params, 'lr':0.01},
            {'params': mat_params, 'lr':0.01}
        ]

        print("Initial parameters: ", optim_params)

        cassi_system, optim_params = optimize_step(cassi_system, optim_params, nV_values, names_catalog, num_iterations, target_dispersion_angle=target_dispersion_angle, central_wavelength = central_wavelength, wavelengths_dispersions = [400., 1000.], optimize_glass = True, ind_prism = 2, patience = patience, temp_cassi = fake_cassi, filename=filename, glass_catalog_names=glass_catalog_names)

        print([cassi_system.system[2].materials[i].name for i in range(len(cassi_system.system[2].materials))])

        optim_params = [optim_params[0]]

        cassi_system, optim_params = optimize_step(lens_group, optim_params, nV_values, names_catalog, num_iterations, target_dispersion_angle=target_dispersion_angle, central_wavelength = central_wavelength, wavelengths_dispersions = [400., 1000.], optimize_glass = False, ind_prism = 2, patience = patience, filename=filename)

        #lens_group.export_system(filepath = filename.replace('.log', '.yaml'))

        pl = cassi_system.plot_setup3D(with_sensor = False, show = False)

        list_source_pos = [torch.tensor([0., 0.])]
        N = 3
        wavelengths = torch.tensor([400., 520.0, 1000.])
        colors = 'rgb'
        max_angle = 0.20*180/np.pi

        pl = cassi_system.compare_wavelength_trace_3D(N, list_source_pos, max_angle, wavelengths, linewidth = 1, plotter = pl, colors = colors, show = True)
        

        wavelengths = torch.tensor([400., 520., 1000.])

        d = torch.stack([torch.tensor([0.]), torch.tensor([0.]), torch.tensor([1.])], dim = -1)

        d = torch.zeros((1,3))
        d[0,-1] = 1
        d = d.repeat(2, 1)

        line_pos, col_pos = 0., 0.

        source_pos = torch.tensor([col_pos, line_pos])

        max_angle = 0.05
        N = 1

        rays = []
        
        for wavelength in wavelengths:
            rays.append(cassi_system.trace_through_system(N, source_pos, max_angle, angles = None, wavelength = wavelength, d=d))
        print("Origins: ", [ray.o[0] for ray in rays])
        print("Directions: ", [ray.d[0] for ray in rays])
        dispersion_angle = torch.atan2(rays[0].d[0][0], rays[0].d[0][2]) - torch.atan2(rays[2].d[0][0], rays[2].d[0][2])
        print("Dispersion angle: ", dispersion_angle*180/np.pi)

        with open(filename, 'a') as f:
            f.write(f"Dispersion angle: {dispersion_angle*180/np.pi}\n")
            f.write(f"Pixel spread on detector: {np.abs(d_F*np.tan(dispersion_angle.detach().cpu().numpy()))/0.00586:.2f} pixels\n")

        pos0 = rays[0](torch.tensor([50.]))
        pos1 = rays[1](torch.tensor([50.]))
        pos2 = rays[2](torch.tensor([50.]))

        print("Delta x: ", pos0[0][0] - pos2[0][0])

        disp_angle_last = torch.atan2(rays[1].d[0][0], rays[1].d[0][2]) - torch.atan2(torch.tensor([0.]), torch.tensor([1.]))
        delta_last = pos1[0][0] - rays[1].o[0][0]

        print("Deviation angle: ", disp_angle_last*180/np.pi)
        print("Delta last: ", delta_last) # Equals disp_angle_last*50



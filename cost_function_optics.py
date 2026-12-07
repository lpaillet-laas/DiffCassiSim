import torch
import numpy as np

import diffoptics as do

from copy import deepcopy, copy
import os

def nV_to_AB(n, V):
    def ivs(a): return 1./a**2
    lambdas = [656.3, 589.3, 486.1]
    B = 0.0 if V == 0 else (n - 1) / V / ( ivs(lambdas[2]) - ivs(lambdas[0]) )
    A = n - B * ivs(lambdas[1])
    return A, B

def glass_catalog_nV_to_AB(cassi_system):
    mat_table = cassi_system.system[2].materials[1].MATERIAL_TABLE

    list_values = torch.zeros((len(mat_table), 2), dtype=torch.float32)
    list_names = []

    i = 0
    for key, value in mat_table.items():
        list_values[i, :] = torch.tensor(nV_to_AB(value[0], value[1]))
        list_names.append(key)
        i += 1
    
    return list_values, list_names #A, B values

def glass_catalog_extract_nV(cassi_system):
    mat_table = cassi_system.system[2].materials[1].MATERIAL_TABLE

    list_values = torch.zeros((len(mat_table), 2), dtype=torch.float32)
    list_names = []

    i = 0
    for key, value in mat_table.items():
        list_values[i, :] = torch.tensor([value[0], value[1]])
        list_names.append(key)
        i += 1
    
    return list_values, list_names #A, B values

def measure_disp_angles(cassi_system, wavelengths, pos = None):
    d = torch.zeros((1,3)).to(cassi_system.device)
    d[0,-1] = 1
    d = d.repeat(2, 1)

    if pos is None:
        line_pos, col_pos = 0., 0.
    else:
        line_pos, col_pos = pos[0], pos[1]

    source_pos = torch.tensor([col_pos, line_pos]).to(cassi_system.device)

    max_angle = 0.0
    N = 1

    angles = torch.zeros((len(wavelengths)), dtype=torch.float32).to(cassi_system.device)
    
    for id_w, wavelength in enumerate(wavelengths):
        ray = cassi_system.trace_through_system(N, source_pos, max_angle, angles = None, wavelength = wavelength, d=d)
        dispersion_angle = torch.atan2(ray.d[0][0], ray.d[0][2]) - torch.atan2(torch.tensor([0.]), torch.tensor([1.]))

        disp_angles_deg = dispersion_angle * 180 / np.pi
        angles[id_w] = disp_angles_deg
    
    return angles

def measure_disp_angles_transv(cassi_system, wavelengths, pos = None):
    d = torch.zeros((1,3)).to(cassi_system.device)
    d[0,-1] = 1
    d = d.repeat(2, 1)

    if pos is None:
        line_pos, col_pos = 0., 0.
    else:
        line_pos, col_pos = pos[0], pos[1]

    source_pos = torch.tensor([col_pos, line_pos]).to(cassi_system.device)

    max_angle = 0.0
    N = 1

    angles = torch.zeros((len(wavelengths)), dtype=torch.float32).to(cassi_system.device)
    
    for id_w, wavelength in enumerate(wavelengths):
        ray = cassi_system.trace_through_system(N, source_pos, max_angle, angles = None, wavelength = wavelength, d=d)
        dispersion_angle = torch.atan2(ray.d[0][1], ray.d[0][2]) - torch.atan2(torch.tensor([0.]), torch.tensor([1.]))

        disp_angles_deg = dispersion_angle * 180 / np.pi
        angles[id_w] = disp_angles_deg
    
    return angles

def measure_distortions_angles(cassi_system, wavelengths, d_F = 35., pixelsize = 5.86e-3, filmsize = [1920, 1200], nb_pts=5):
    x = torch.linspace(-0.5*filmsize[0]*pixelsize, 0.5*filmsize[0]*pixelsize, nb_pts, device=cassi_system.device)
    y = torch.linspace(-0.5*filmsize[1]*pixelsize, 0.5*filmsize[1]*pixelsize, nb_pts, device=cassi_system.device)
    X, Y = torch.meshgrid(x, y, indexing='xy')

    o = torch.stack((X,Y,torch.zeros_like(X, device=cassi_system.device)), axis=2)

    d = torch.zeros((1,1,3), device=cassi_system.device)
    d[0,0,-1] = 1
    d = d.repeat(X.shape[0], X.shape[1], 1)

    if not isinstance(wavelengths, torch.Tensor):
        wavelengths = torch.tensor(wavelengths, device=cassi_system.device)

    final_pos = torch.zeros((wavelengths.shape[0], X.shape[0], X.shape[1], 2), device=cassi_system.device)

    for id_w, wavelength in enumerate(wavelengths):
        rays = do.Ray(o, d, wavelength, device=cassi_system.device)
        rays = cassi_system.trace_through_system(wavelength = wavelength, ray = rays)

        disp_angles_x = torch.atan2(rays.d[..., 0], rays.d[..., 2]) - torch.atan2(torch.tensor([0.], device=cassi_system.device), torch.tensor([1.], device=cassi_system.device))
        disp_angles_y = torch.atan2(rays.d[..., 1], rays.d[..., 2]) - torch.atan2(torch.tensor([0.], device=cassi_system.device), torch.tensor([1.], device=cassi_system.device))

        pos_x = d_F*torch.tan(disp_angles_x)
        pos_y = d_F*torch.tan(disp_angles_y)

        final_pos[id_w, ..., 0] = pos_x.reshape(X.shape[0], X.shape[1])
        final_pos[id_w, ..., 1] = pos_y.reshape(X.shape[0], X.shape[1])
    
    return final_pos

def evaluate_distortions_angles(cassi_system, wavelengths, d_F = 35., pixelsize = 5.86e-3, filmsize = [1920, 1200], nb_pts=5):
    final_pos_system = measure_distortions_angles(cassi_system, wavelengths, d_F=d_F, pixelsize=pixelsize, filmsize=filmsize, nb_pts=nb_pts)

    x = torch.linspace(-0.5*filmsize[0]*pixelsize, 0.5*filmsize[0]*pixelsize, nb_pts, device=cassi_system.device)
    y = torch.linspace(-0.5*filmsize[1]*pixelsize, 0.5*filmsize[1]*pixelsize, nb_pts, device=cassi_system.device)
    X, Y = torch.meshgrid(x, y, indexing='xy')

    no_dist_grid = torch.stack((-X.flatten(), -Y.flatten()), dim=1).to(cassi_system.device)
    no_dist_grid = no_dist_grid.reshape((1, nb_pts, nb_pts, 2))
    no_dist_grid = no_dist_grid.repeat(wavelengths.shape[0], 1, 1, 1)

    final_pos_system = final_pos_system - final_pos_system[:, nb_pts//2, nb_pts//2, :].reshape((wavelengths.shape[0], 1, 1, 2))

    distortions = torch.sqrt((final_pos_system[..., 0] - no_dist_grid[..., 0])**2 + (final_pos_system[..., 1] - no_dist_grid[..., 1])**2)

    #distortions = final_pos_system - no_dist_grid

    cost_mean = torch.mean(distortions)

    #print("Mean disto: ", cost_mean.item())
    cost_max = torch.max(distortions)

    return cost_mean, cost_max, distortions





def evaluate_glass_distance(mat_A, mat_B, nV_values):
    spread_A = torch.max(nV_values[:, 0]) - torch.min(nV_values[:, 0])
    spread_B = torch.max(nV_values[:, 1]) - torch.min(nV_values[:, 1])

    #print("Spread A: ", spread_A.item(), "Spread B: ", spread_B.item())

    dist_A = (mat_A - nV_values[:, 0]) / spread_A
    dist_B = (mat_B - nV_values[:, 1]) / spread_B

    dist = torch.sqrt(dist_A**2 + dist_B**2)
    #dist = torch.abs(dist_A) + torch.abs(dist_B)
    min_dist = torch.min(dist)
    min_index = torch.argmin(dist)

    return min_dist, min_index


def evaluate_distance_glasses(cassi_system, nV_values, ind_prism = 2):
    mat1_n = cassi_system.system[ind_prism].materials[1].n
    mat1_V = cassi_system.system[ind_prism].materials[1].V

    mat2_n = cassi_system.system[ind_prism].materials[2].n
    mat2_V = cassi_system.system[ind_prism].materials[2].V

    mat3_n = cassi_system.system[ind_prism].materials[3].n
    mat3_V = cassi_system.system[ind_prism].materials[3].V

    dist1, ind1 = evaluate_glass_distance(mat1_n, mat1_V, nV_values)
    dist2, ind2 = evaluate_glass_distance(mat2_n, mat2_V, nV_values)
    dist3, ind3 = evaluate_glass_distance(mat3_n, mat3_V, nV_values)

    cost = torch.sqrt(dist1**2 + dist2**2 + dist3**2).to(cassi_system.device)

    return cost, ind1, ind2, ind3

def evaluate_direct_view(cassi_system, wavelength = 532.):
    wavelength = torch.tensor(wavelength).to(cassi_system.device) if not isinstance(wavelength, torch.Tensor) else wavelength.to(cassi_system.device)

    d = torch.zeros((1,3)).to(cassi_system.device)
    d[0,-1] = 1
    d = d.repeat(2, 1)

    line_pos, col_pos = 0., 0.

    source_pos = torch.tensor([col_pos, line_pos]).to(cassi_system.device)

    max_angle = 0.00001
    N = 1
    
    if (wavelength.ndim == 0) or (wavelength.shape[0] == 1):
        ray = cassi_system.trace_through_system(N, source_pos, max_angle, angles = None, wavelength = wavelength, d=d)
        disp_angle_last = torch.atan2(ray.d[0][0], ray.d[0][2]) - torch.atan2(torch.tensor([0.], device=cassi_system.device), torch.tensor([1.], device=cassi_system.device))

        disp_angle_last_deg = disp_angle_last * 180 / np.pi
        #print("Angle: ", disp_angle_last_deg.item())

        cost = torch.abs(disp_angle_last_deg)
    elif wavelength.shape[0] > 1:
        disp_angle_last_deg = torch.zeros(wavelength.shape[0])
        for i, wl in enumerate(wavelength):
            ray = cassi_system.trace_through_system(N, source_pos, max_angle, angles = None, wavelength = wl, d=d)
            #print("Ray: ", ray)
            disp_angle_last = torch.atan2(ray.d[0][0], ray.d[0][2]) - torch.atan2(torch.tensor([0.], device=cassi_system.device), torch.tensor([1.], device=cassi_system.device))

            disp_angle_last_deg[i] = disp_angle_last * 180 / np.pi
        cost = torch.abs(disp_angle_last_deg).min()
    #print(wavelength if (wavelength.ndim == 0) or (wavelength.shape[0] == 1) else wavelength[torch.argmin(torch.abs(disp_angle_last_deg))])
    return cost, wavelength if (wavelength.ndim == 0) or (wavelength.shape[0] == 1) else wavelength[torch.argmin(torch.abs(disp_angle_last_deg))]

def evaluate_dispersion_angle(cassi_system, wavelengths=[400., 800.], target_angle = 0.):
    wavelengths = torch.tensor(wavelengths).to(cassi_system.device) if not isinstance(wavelengths, torch.Tensor) else wavelengths.to(cassi_system.device)

    d = torch.zeros((1,3))
    d[0,-1] = 1
    d = d.repeat(2, 1)

    line_pos, col_pos = 0., 0.

    source_pos = torch.tensor([col_pos, line_pos]).to(cassi_system.device)

    max_angle = 0.0
    N = 1

    rays = []
    
    for wavelength in wavelengths:
        rays.append(cassi_system.trace_through_system(N, source_pos, max_angle, angles = None, wavelength = wavelength, d=d))
    dispersion_angle = torch.atan2(rays[0].d[0][0], rays[0].d[0][2]) - torch.atan2(rays[1].d[0][0], rays[1].d[0][2])

    disp_angles_deg = dispersion_angle * 180 / np.pi

    cost = torch.abs(disp_angles_deg)
    cost = (cost - target_angle)**2
    #cost = torch.abs(cost - target_angle)

    return cost

def evaluate_fit_dispersion(cassi_system, wavelengths_dispersions = [400., 420., 440., 990.], ratio_disp = 1., disp_values = None):

    disp_angles_deg = measure_disp_angles(cassi_system, wavelengths_dispersions)
            
    #cost = torch.abs(disp_angles_deg - disp_values*ratio_disp)
    cost = disp_angles_deg - torch.arctan(ratio_disp*torch.tan(disp_values*np.pi/180.))*180./np.pi

    #cost = cost.mean()
    #cost = cost.max()
    cost = torch.var(cost)
    #cost = torch.abs(cost).mean()

    return cost

def evaluate_cost_functions(cassi_system, cost_weights, target_dispersion_angle, iteration_number, nV_values, names_catalog, central_wavelength = 520., wavelengths_dispersions = [400., 800.], optimize_glass=True, ind_prism=2, temp_cassi = None, filename = ''):
    if optimize_glass:
        cost_glass, ind1, ind2, ind3 = evaluate_distance_glasses(cassi_system, nV_values, ind_prism=ind_prism)
    else:
        cost_glass = torch.tensor([0.], device=cassi_system.device)

    if cost_weights['dv'] != 0.0:
        cost_direct_view, cent_wav = evaluate_direct_view(cassi_system, wavelength=central_wavelength)
    else:
        cent_wav = 520.
        cost_direct_view = torch.tensor([0.], device=cassi_system.device)

    cost_dispersion = evaluate_dispersion_angle(cassi_system, wavelengths=wavelengths_dispersions, target_angle =target_dispersion_angle)

    if cost_weights['distortion'] != 0.0:
        cost_distortion_mean, cost_distortion, _ = evaluate_distortions_angles(cassi_system, torch.linspace(wavelengths_dispersions[0], wavelengths_dispersions[-1], 10), d_F = float(filename.split('_f')[-1].split('_')[0]), pixelsize = cassi_system.system[0].pixel_size, filmsize = cassi_system.system[0].film_size, nb_pts=7)
    else:
        cost_distortion = torch.tensor([0.], device=cassi_system.device)

    if optimize_glass and (cost_weights['fake_glass'] != 0.0) and temp_cassi is not None:
        temp_cassi.system[ind_prism].materials[1].name = names_catalog[ind1]
        temp_cassi.system[ind_prism].materials[2].name = names_catalog[ind2]
        temp_cassi.system[ind_prism].materials[3].name = names_catalog[ind3]

        temp_cassi.system[ind_prism].materials[1].A, temp_cassi.system[ind_prism].materials[1].B = temp_cassi.system[ind_prism].materials[1]._lookup_material()
        temp_cassi.system[ind_prism].materials[2].A, temp_cassi.system[ind_prism].materials[2].B = temp_cassi.system[ind_prism].materials[2]._lookup_material()
        temp_cassi.system[ind_prism].materials[3].A, temp_cassi.system[ind_prism].materials[3].B = temp_cassi.system[ind_prism].materials[3]._lookup_material()

        fake_cost_direct_view, _ = evaluate_direct_view(temp_cassi, wavelength=central_wavelength)
        fake_cost_dispersion = evaluate_dispersion_angle(temp_cassi, wavelengths=wavelengths_dispersions, target_angle=target_dispersion_angle)

        cost_fake_glass = torch.sqrt(cost_weights['dv']*(cost_direct_view - fake_cost_direct_view)**2 + cost_weights['dispersion']*(cost_dispersion - fake_cost_dispersion)**2)
    else:
        cost_fake_glass = torch.tensor([0.], device=cassi_system.device)
    

    
    loss = cost_weights['glass'] * cost_glass + cost_weights['dv'] * cost_direct_view + cost_weights['dispersion'] * cost_dispersion + cost_weights['fake_glass'] * cost_fake_glass + cost_weights['distortion'] * cost_distortion

    print(f"Iteration {iteration_number}: Cost glass: {cost_glass.item():.4f}, Cost fake glass: {cost_fake_glass.item():.4f}, Cost direct view: {cost_direct_view.item():.4f}, Cost dispersion: {cost_dispersion.item():.4f}, Cost distortions: {cost_distortion.item():.4f}, Total loss:  {loss.item():.4f}")

    if filename != "":
        with open(filename, 'a') as f:
            f.write(f"Iteration {iteration_number}: Loss: {loss.item():.4f}, Cost glass: {cost_glass.item():.4f}, Cost fake glass: {cost_fake_glass.item():.4f}, Cost direct view: {cost_direct_view.item():.4f}, Cost dispersion: {cost_dispersion.item():.4f}, Cost distortions: {cost_distortion.item():.4f}\n")

    if optimize_glass:
        return loss, ind1, ind2, ind3, cent_wav
    else:
        return loss, None, None, None, cent_wav
    
def evaluate_cost_functions_fit_disp(cassi_system, cost_weights, target_dispersion_angle, iteration_number, nV_values, names_catalog, central_wavelength = 520., wavelengths_dispersions = [400., 420., 440., 990.], ratio_disp = 1., disp_values = None, optimize_glass=True, ind_prism=2, temp_cassi = None, filename = ''):
    if optimize_glass:
        cost_glass, ind1, ind2, ind3 = evaluate_distance_glasses(cassi_system, nV_values, ind_prism=ind_prism)
    else:
        cost_glass = torch.tensor([0.])

    if cost_weights['dv'] != 0.0:
        cost_direct_view, cent_wav = evaluate_direct_view(cassi_system, wavelength=central_wavelength)
    else:
        cent_wav = 520.
        cost_direct_view = torch.tensor([0.])

    cost_dispersion = evaluate_fit_dispersion(cassi_system, wavelengths_dispersions=wavelengths_dispersions, ratio_disp=ratio_disp, disp_values=disp_values)

    if optimize_glass and (cost_weights['fake_glass'] != 0.0) and temp_cassi is not None:
        temp_cassi.system[ind_prism].materials[1].name = names_catalog[ind1]
        temp_cassi.system[ind_prism].materials[2].name = names_catalog[ind2]
        temp_cassi.system[ind_prism].materials[3].name = names_catalog[ind3]

        temp_cassi.system[ind_prism].materials[1].A, temp_cassi.system[ind_prism].materials[1].B = temp_cassi.system[ind_prism].materials[1]._lookup_material()
        temp_cassi.system[ind_prism].materials[2].A, temp_cassi.system[ind_prism].materials[2].B = temp_cassi.system[ind_prism].materials[2]._lookup_material()
        temp_cassi.system[ind_prism].materials[3].A, temp_cassi.system[ind_prism].materials[3].B = temp_cassi.system[ind_prism].materials[3]._lookup_material()

        fake_cost_direct_view, _ = evaluate_direct_view(temp_cassi, wavelength=central_wavelength)
        fake_cost_dispersion = evaluate_fit_dispersion(temp_cassi, wavelengths_dispersions=wavelengths_dispersions, ratio_disp=ratio_disp, disp_values=disp_values)

        cost_fake_glass = torch.sqrt(cost_weights['dv']*(cost_direct_view - fake_cost_direct_view)**2 + cost_weights['fit_disp']*(cost_dispersion - fake_cost_dispersion)**2)
    else:
        cost_fake_glass = torch.tensor([0.])
    

    
    loss = cost_weights['glass'] * cost_glass + cost_weights['dv'] * cost_direct_view + cost_weights['fit_disp'] * cost_dispersion + cost_weights['fake_glass'] * cost_fake_glass

    print(f"Iteration {iteration_number}: Cost glass: {cost_glass.item():.4f}, Cost fake glass: {cost_fake_glass.item():.4f}, Cost direct view: {cost_direct_view.item():.4f}, Cost fit dispersion: {cost_dispersion.item():.4f}, Total loss:  {loss.item():.4f}")

    if filename != "":
        with open(filename, 'a') as f:
            f.write(f"Iteration {iteration_number}: Loss: {loss.item():.4f}, Cost glass: {cost_glass.item():.4f}, Cost fake glass: {cost_fake_glass.item():.4f}, Cost direct view: {cost_direct_view.item():.4f}, Cost fit dispersion: {cost_dispersion.item():.4f}\n")

    if optimize_glass:
        return loss, ind1, ind2, ind3, cent_wav
    else:
        return loss, None, None, None, cent_wav
    
def setup_optimizer(optim_params, num_iterations):
    optimizer = torch.optim.Adam(optim_params)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_iterations, eta_min=1e-6)
    return optimizer, scheduler

def optimize_step(cassi_system, optim_params, nV_values, names_catalog, nb_iterations, target_dispersion_angle = 3, central_wavelength = 520., wavelengths_dispersions = [400., 800.], optimize_glass = True, ind_prism = 2, patience = 30, temp_cassi = None, filename = "", glass_catalog_names=""):

    cost_weights = {'glass': 5.0,
                    'dv': 10.0,
                    'dispersion': 20.0,
                    'fake_glass': 0.0}  # dev 0.2139928 disp 0.5465
    
    # cost_weights = {'glass': 5.0,
    #                 'dv': 10.0,
    #                 'dispersion': 20.0,
    #                 'fake_glass': 5.0} # dev 0.6473 disp 0.7943
    
    # cost_weights = {'glass': 5.0,
    #                 'dv': 10.0,
    #                 'dispersion': 15.0,
    #                 'fake_glass': 10.0}

    # cost_weights = {'glass': 100.0,
    #                 'dv': 10.0 if not optimize_glass else 2.0,
    #                 'dispersion': 20.0,
    #                 'fake_glass': 2.5}

    cost_weights = {'glass': 50.0,
                    'dv': 10.0,
                    'dispersion': 20.0,
                    'fake_glass': 1.0}

    # For f=35
    cost_weights = {'glass': 5.0,
                    'dv': 10.0 if optimize_glass else 20.0,
                    'dispersion': 50.0 if optimize_glass else 10.0,
                    'fake_glass': 0.0,
                    'distortion': 10.0}
    
    # For f=18
    # cost_weights = {'glass': 10.0,
    #                 'dv': 50.0 if optimize_glass else 50.0,
    #                 'dispersion': 50.0 if optimize_glass else 10.0,
    #                 'fake_glass': 0.0,
    #                 'distortion': 0.*10.0}

    # For f=25
    # cost_weights = {'glass': 5.0,
    #                 'dv': 15.0 if optimize_glass else 20.0,
    #                 'dispersion': 50.0 if optimize_glass else 10.0,
    #                 'fake_glass': 0.0,
    #                 'distortion': 10.0}
    
    # For f=16
    # cost_weights = {'glass': 10.0,
    #                 'dv': 0.*10.0 if optimize_glass else 20.0,
    #                 'dispersion': 0.*50.0 if optimize_glass else 10.0,
    #                 'fake_glass': 0.0,
    #                 'distortion': 100.0}
    
    # For f=50
    cost_weights = {'glass': 5.0,
                    'dv': 10.0 if optimize_glass else 20.0,
                    'dispersion': 50.0 if optimize_glass else 10.0,
                    'fake_glass': 0.0,
                    'distortion': 10.0}

    original_glass_weight = cost_weights['glass']
    
    optimizer, scheduler = setup_optimizer(optim_params, nb_iterations)
    non_improvement_count = 0
    best_loss = float('inf')

    if filename != "":
        if os.path.exists(filename):
            with open(filename, 'a') as f:
                f.write(f"\n----------------------- Step 2: fixed glass -----------------------\n\n")
        else:
            with open(filename, 'w') as f:
                f.write("Starting optimization...\n")
                f.write(f"Target dispersion angle: {target_dispersion_angle}\n")
                f.write(f"Central wavelength: {','.join([str(w) for w in central_wavelength]) if isinstance(central_wavelength, list) else central_wavelength}\n")
                f.write(f"Glass catalogs: {','.join(glass_catalog_names)}\n")
                f.write(f"Number of iterations: {nb_iterations}\n")
                f.write(f"Optimization parameters: {optim_params}\n")
                f.write(f"Cost weights: {cost_weights}\n\n")

    for iter in range(nb_iterations):
        cost_weights['glass'] = original_glass_weight*iter


        optimizer.zero_grad()
        loss, ind1, ind2, ind3, cent_wav = evaluate_cost_functions(cassi_system, cost_weights, target_dispersion_angle, iter, nV_values, names_catalog, central_wavelength=central_wavelength, wavelengths_dispersions = wavelengths_dispersions, optimize_glass=optimize_glass, ind_prism=ind_prism, temp_cassi = temp_cassi, filename = filename)

        current_loss = loss.clone().detach().cpu().item()

        if iter % 10 == 0 or iter == 0:
            print(f'Iteration {iter}, Loss: {current_loss}')

            details = {
                'iteration': iter,
                'reason_for_stopping': 'no improvement' if non_improvement_count >= patience else 'completed',
                'end_parameters': {
                        'angle1': optim_params[0]['params'][0].item(), 'angle2': optim_params[0]['params'][1].item(), 'mat1_name': cassi_system.system[2].materials[1].name, 'mat1_n': cassi_system.system[2].materials[1].n, 'mat2_name': cassi_system.system[2].materials[2].name,'mat1_V': cassi_system.system[2].materials[1].V, 'mat2_n': cassi_system.system[2].materials[2].n, 'mat2_V': cassi_system.system[2].materials[2].V, 'mat3_name': cassi_system.system[2].materials[3].name, 'mat3_n': cassi_system.system[2].materials[3].n, 'mat3_V': cassi_system.system[2].materials[3].V
        
                },
                # 'end_parameters': {
                #         'angle1': optim_params[0]['params'][0].item(), 'angle2': optim_params[0]['params'][1].item(), 'angle3': optim_params[0]['params'][2].item(), 'mat1_name': cassi_system.system[2].materials[1].name, 'mat1_n': cassi_system.system[2].materials[1].n, 'mat2_name': cassi_system.system[2].materials[2].name,'mat1_V': cassi_system.system[2].materials[1].V, 'mat2_n': cassi_system.system[2].materials[2].n, 'mat2_V': cassi_system.system[2].materials[2].V, 'mat3_name': cassi_system.system[2].materials[3].name, 'mat3_n': cassi_system.system[2].materials[3].n, 'mat3_V': cassi_system.system[2].materials[3].V
        
                # },
                #'optical system values': {param_name: (param.item() if 'deviation' not in param_name else math.degrees(param.item())) for param_name, param in interesting_values.items()},
                'current_loss': current_loss,
            }
            print(details)
            if filename != "":
                with open(filename, 'a') as f:
                    f.write(f"Details: {details}\n")
        
        loss.backward(retain_graph=True)
        optimizer.step()
        scheduler.step()

        #angle1optim = optim_params[0]['params'][0]
        #angle2optim = optim_params[0]['params'][1]
        #angle3optim = optim_params[0]['params'][2]
        angle2optim = optim_params[0]['params'][0]
        angle3optim = optim_params[0]['params'][1]

        #angle1 = angle1optim
        angle1 = angle2optim - angle3optim
        angle2 = angle2optim - angle1
        angle3 = 2*angle3optim - angle2
        angle4 = angle2optim - angle3

        R_prism = cassi_system.system[ind_prism].surfaces[0].r


        cassi_system.system[ind_prism].surfaces[0].ai[2] = -torch.tan(angle1*np.pi/180)

        cassi_system.system[ind_prism].surfaces[1].ai[2] = torch.tan(angle2*np.pi/180)
        cassi_system.system[ind_prism].surfaces[1].d = R_prism*(torch.tan(angle2*np.pi/180) + torch.abs(torch.tan(angle1*np.pi/180)))

        cassi_system.system[ind_prism].surfaces[2].ai[2] = -torch.tan(angle3*np.pi/180)
        cassi_system.system[ind_prism].surfaces[2].d = cassi_system.system[2].surfaces[1].d + R_prism*(torch.tan(angle2*np.pi/180) + torch.abs(torch.tan(angle3*np.pi/180)))

        cassi_system.system[ind_prism].surfaces[3].ai[2] = torch.tan(angle4*np.pi/180)
        cassi_system.system[ind_prism].surfaces[3].d = cassi_system.system[2].surfaces[2].d + R_prism*(torch.tan(angle3*np.pi/180) + torch.tan(angle4*np.pi/180))

        cassi_system.system[ind_prism].materials[3].n = cassi_system.system[ind_prism].materials[1].n
        cassi_system.system[ind_prism].materials[3].V = cassi_system.system[ind_prism].materials[1].V

        cassi_system.system[ind_prism].materials[1].A, cassi_system.system[ind_prism].materials[1].B = nV_to_AB(cassi_system.system[ind_prism].materials[1].n, cassi_system.system[ind_prism].materials[1].V)
        cassi_system.system[ind_prism].materials[2].A, cassi_system.system[ind_prism].materials[2].B = nV_to_AB(cassi_system.system[ind_prism].materials[2].n, cassi_system.system[ind_prism].materials[2].V)
        cassi_system.system[ind_prism].materials[3].A, cassi_system.system[ind_prism].materials[3].B = nV_to_AB(cassi_system.system[ind_prism].materials[3].n, cassi_system.system[ind_prism].materials[3].V)

        # pl = cassi_system.plot_setup3D(with_sensor = False, show = False)

        # list_source_pos = [torch.tensor([0., 0.])]
        # N = 3
        # wavelengths = torch.tensor([450., 520.0, 650.])
        # colors = 'rgb'
        # max_angle = 0.20*180/np.pi

        # pl = cassi_system.compare_wavelength_trace_3D(N, list_source_pos, max_angle, wavelengths, linewidth = 1, plotter = pl, colors = colors, show = True)

        if current_loss < best_loss:
            best_loss = current_loss
            non_improvement_count = 0
            best_params = optim_params
        else:
            non_improvement_count += 1
        
        if non_improvement_count >= patience:
            print(f"Stopping optimization after {nb_iterations} iterations due to no improvement for {patience} iterations.")
            optim_params = best_params
            break
    
    details = {
        'iteration': iter,
        'reason_for_stopping': 'no improvement' if non_improvement_count >= patience else 'completed',
        'end_parameters': {
                'angle1': optim_params[0]['params'][0].item(), 'angle2': optim_params[0]['params'][1].item(), 'mat1_name': cassi_system.system[2].materials[1].name, 'mat1_n': cassi_system.system[2].materials[1].n, 'mat2_name': cassi_system.system[2].materials[2].name,'mat1_V': cassi_system.system[2].materials[1].V, 'mat2_n': cassi_system.system[2].materials[2].n, 'mat2_V': cassi_system.system[2].materials[2].V, 'mat3_name': cassi_system.system[2].materials[3].name, 'mat3_n': cassi_system.system[2].materials[3].n, 'mat3_V': cassi_system.system[2].materials[3].V

        },
        # 'end_parameters': {
        #         'angle1': optim_params[0]['params'][0].item(), 'angle2': optim_params[0]['params'][1].item(), 'angle3': optim_params[0]['params'][2].item(), 'mat1_name': cassi_system.system[2].materials[1].name, 'mat1_n': cassi_system.system[2].materials[1].n, 'mat2_name': cassi_system.system[2].materials[2].name,'mat1_V': cassi_system.system[2].materials[1].V, 'mat2_n': cassi_system.system[2].materials[2].n, 'mat2_V': cassi_system.system[2].materials[2].V, 'mat3_name': cassi_system.system[2].materials[3].name, 'mat3_n': cassi_system.system[2].materials[3].n, 'mat3_V': cassi_system.system[2].materials[3].V

        # },
        #'optical system values': {param_name: (param.item() if 'deviation' not in param_name else math.degrees(param.item())) for param_name, param in interesting_values.items()},
        'current_loss': current_loss,
    }
    print(details)
    if filename != "":
        with open(filename, 'a') as f:
            f.write(f"Details: {details}\n")
    
    with open(filename, 'a') as f:
        f.write(f"------ Central wavelength: {cent_wav.item() if isinstance(cent_wav, torch.Tensor) else cent_wav}\n")
        f.write(f"Dispersion pre glass: {measure_disp_angles(cassi_system, [400., 1000.])}\n")
        
    if optimize_glass:
        print("Done")
        cassi_system.system[ind_prism].materials[1].name = names_catalog[ind1]
        cassi_system.system[ind_prism].materials[2].name = names_catalog[ind2]
        cassi_system.system[ind_prism].materials[3].name = names_catalog[ind3]

        # cassi_system.system[ind_prism].materials[1]._lookup_material()
        # cassi_system.system[ind_prism].materials[2]._lookup_material()
        # cassi_system.system[ind_prism].materials[3]._lookup_material()

        cassi_system.system[ind_prism].materials[1].A, cassi_system.system[ind_prism].materials[1].B = cassi_system.system[ind_prism].materials[1]._lookup_material()
        cassi_system.system[ind_prism].materials[2].A, cassi_system.system[ind_prism].materials[2].B = cassi_system.system[ind_prism].materials[2]._lookup_material()
        cassi_system.system[ind_prism].materials[3].A, cassi_system.system[ind_prism].materials[3].B = cassi_system.system[ind_prism].materials[3]._lookup_material()

    return cassi_system, optim_params

def optimize_step_fit_disp(cassi_system, optim_params, nV_values, names_catalog, nb_iterations, target_dispersion_angle = 3, central_wavelength = 520., wavelengths_dispersions = [400., 420., 440., 990.], ratio_disp = 1., disp_values = None, optimize_glass = True, ind_prism = 2, patience = 30, temp_cassi = None, filename = "", glass_catalog_names=""):

    if disp_values is None:
        raise ValueError("disp_values must be provided for fit_disp optimization.")

    cost_weights = {'glass': 200.0,
                    'dv': 10.0,
                    'fit_disp': 20.0,
                    'fake_glass': 0.*1.0}
    
    cost_weights = {'glass': 5.0,
                    'dv': 10.0 if optimize_glass else 20.0,
                    'fit_disp': 100.0 if optimize_glass else 10.0,
                    'fake_glass': 0.0}
    
    # For ratio = 35./18. (??? should be /16)
    cost_weights = {'glass': 12.0,
                    'dv': 1.5 if optimize_glass else 20.0,
                    'fit_disp': 200.0 if optimize_glass else 10.0,
                    'fake_glass': 0.0}
    
    original_glass_weight = cost_weights['glass']
    original_dv_weight = cost_weights['dv']
    
    optimizer, scheduler = setup_optimizer(optim_params, nb_iterations)
    non_improvement_count = 0
    best_loss = float('inf')

    if filename != "":
        if os.path.exists(filename):
            with open(filename, 'a') as f:
                f.write(f"\n----------------------- Step 2: fixed glass -----------------------\n\n")
        else:
            with open(filename, 'w') as f:
                f.write("Starting optimization...\n")
                f.write(f"Reference wavelengths: {wavelengths_dispersions}\n")
                f.write(f"Ratio dispersion: {ratio_disp}\n")
                f.write(f"Central wavelength: {','.join([str(w) for w in central_wavelength]) if isinstance(central_wavelength, list) else central_wavelength}\n")
                f.write(f"Glass catalogs: {','.join(glass_catalog_names)}\n")
                f.write(f"Number of iterations: {nb_iterations}\n")
                f.write(f"Optimization parameters: {optim_params}\n")
                f.write(f"Cost weights: {cost_weights}\n\n")

    for iter in range(nb_iterations):
        cost_weights['glass'] = original_glass_weight*iter
        cost_weights['dv'] = original_dv_weight*np.log(iter+1)/np.log(2)

        optimizer.zero_grad()
        loss, ind1, ind2, ind3, cent_wav = evaluate_cost_functions_fit_disp(cassi_system, cost_weights, target_dispersion_angle, iter, nV_values, names_catalog, central_wavelength=central_wavelength, wavelengths_dispersions = wavelengths_dispersions, ratio_disp = ratio_disp, disp_values = disp_values, optimize_glass=optimize_glass, ind_prism=ind_prism, temp_cassi = temp_cassi, filename = filename)

        current_loss = loss.clone().detach().cpu().item()

        if (iter+1) % 10 == 0 or iter == 0:
            print(f'Iteration {iter}, Loss: {current_loss}')

            details = {
                'iteration': iter,
                'reason_for_stopping': 'no improvement' if non_improvement_count >= patience else 'completed',
                'end_parameters': {
                        'angle1': optim_params[0]['params'][0].item(), 'angle2': optim_params[0]['params'][1].item(), 'mat1_name': cassi_system.system[2].materials[1].name, 'mat1_n': cassi_system.system[2].materials[1].n, 'mat2_name': cassi_system.system[2].materials[2].name,'mat1_V': cassi_system.system[2].materials[1].V, 'mat2_n': cassi_system.system[2].materials[2].n, 'mat2_V': cassi_system.system[2].materials[2].V, 'mat3_name': cassi_system.system[2].materials[3].name, 'mat3_n': cassi_system.system[2].materials[3].n, 'mat3_V': cassi_system.system[2].materials[3].V
        
                },
                # 'end_parameters': {
                #         'angle1': optim_params[0]['params'][0].item(), 'angle2': optim_params[0]['params'][1].item(), 'angle3': optim_params[0]['params'][2].item(), 'mat1_name': cassi_system.system[2].materials[1].name, 'mat1_n': cassi_system.system[2].materials[1].n, 'mat2_name': cassi_system.system[2].materials[2].name,'mat1_V': cassi_system.system[2].materials[1].V, 'mat2_n': cassi_system.system[2].materials[2].n, 'mat2_V': cassi_system.system[2].materials[2].V, 'mat3_name': cassi_system.system[2].materials[3].name, 'mat3_n': cassi_system.system[2].materials[3].n, 'mat3_V': cassi_system.system[2].materials[3].V
        
                # },
                #'optical system values': {param_name: (param.item() if 'deviation' not in param_name else math.degrees(param.item())) for param_name, param in interesting_values.items()},
                'current_loss': current_loss,
            }
            print(details)
            if filename != "":
                with open(filename, 'a') as f:
                    f.write(f"Details: {details}\n")
        
        loss.backward(retain_graph=True)
        optimizer.step()
        scheduler.step()

        #angle1optim = optim_params[0]['params'][0]
        #angle2optim = optim_params[0]['params'][1]
        #angle3optim = optim_params[0]['params'][2]
        angle2optim = optim_params[0]['params'][0]
        angle3optim = optim_params[0]['params'][1]

        #angle1 = angle1optim
        angle1 = angle2optim - angle3optim
        angle2 = angle2optim - angle1
        angle3 = 2*angle3optim - angle2
        angle4 = angle2optim - angle3

        R_prism = cassi_system.system[ind_prism].surfaces[0].r


        cassi_system.system[ind_prism].surfaces[0].ai[2] = -torch.tan(angle1*np.pi/180)

        cassi_system.system[ind_prism].surfaces[1].ai[2] = torch.tan(angle2*np.pi/180)
        cassi_system.system[ind_prism].surfaces[1].d = R_prism*(torch.tan(angle2*np.pi/180) + torch.abs(torch.tan(angle1*np.pi/180)))

        cassi_system.system[ind_prism].surfaces[2].ai[2] = -torch.tan(angle3*np.pi/180)
        cassi_system.system[ind_prism].surfaces[2].d = cassi_system.system[2].surfaces[1].d + R_prism*(torch.tan(angle2*np.pi/180) + torch.abs(torch.tan(angle3*np.pi/180)))

        cassi_system.system[ind_prism].surfaces[3].ai[2] = torch.tan(angle4*np.pi/180)
        cassi_system.system[ind_prism].surfaces[3].d = cassi_system.system[2].surfaces[2].d + R_prism*(torch.tan(angle3*np.pi/180) + torch.tan(angle4*np.pi/180))

        cassi_system.system[ind_prism].materials[3].n = cassi_system.system[ind_prism].materials[1].n
        cassi_system.system[ind_prism].materials[3].V = cassi_system.system[ind_prism].materials[1].V

        cassi_system.system[ind_prism].materials[1].A, cassi_system.system[ind_prism].materials[1].B = nV_to_AB(cassi_system.system[ind_prism].materials[1].n, cassi_system.system[ind_prism].materials[1].V)
        cassi_system.system[ind_prism].materials[2].A, cassi_system.system[ind_prism].materials[2].B = nV_to_AB(cassi_system.system[ind_prism].materials[2].n, cassi_system.system[ind_prism].materials[2].V)
        cassi_system.system[ind_prism].materials[3].A, cassi_system.system[ind_prism].materials[3].B = nV_to_AB(cassi_system.system[ind_prism].materials[3].n, cassi_system.system[ind_prism].materials[3].V)

        # pl = cassi_system.plot_setup3D(with_sensor = False, show = False)

        # list_source_pos = [torch.tensor([0., 0.])]
        # N = 3
        # wavelengths = torch.tensor([450., 520.0, 650.])
        # colors = 'rgb'
        # max_angle = 0.20*180/np.pi

        # pl = cassi_system.compare_wavelength_trace_3D(N, list_source_pos, max_angle, wavelengths, linewidth = 1, plotter = pl, colors = colors, show = True)

        if current_loss < best_loss:
            best_loss = current_loss
            non_improvement_count = 0
        else:
            non_improvement_count += 1
        
        if non_improvement_count >= patience:
            print(f"Stopping optimization after {nb_iterations} iterations due to no improvement for {patience} iterations.")
            break
    
    if optimize_glass:
        with open(filename, 'a') as f:
            f.write(f"------ Central wavelength: {cent_wav.item() if isinstance(cent_wav, torch.Tensor) else cent_wav}\n")
            f.write(f"Reference wavelengths pre glass change: {wavelengths_dispersions}\n")
            f.write(f"Original dispersion angles pre glass change: {disp_values}\n")
            f.write(f"Ratioed original dispersion angles: {torch.arctan(torch.tan(disp_values*np.pi/180.)*ratio_disp)*180./np.pi}\n")
            f.write(f"Final disp angles: {measure_disp_angles(cassi_system, wavelengths = wavelengths_dispersions)}\n")
        
    if optimize_glass:
        print("Done")
        cassi_system.system[ind_prism].materials[1].name = names_catalog[ind1]
        cassi_system.system[ind_prism].materials[2].name = names_catalog[ind2]
        cassi_system.system[ind_prism].materials[3].name = names_catalog[ind3]

        # cassi_system.system[ind_prism].materials[1]._lookup_material()
        # cassi_system.system[ind_prism].materials[2]._lookup_material()
        # cassi_system.system[ind_prism].materials[3]._lookup_material()

        cassi_system.system[ind_prism].materials[1].A, cassi_system.system[ind_prism].materials[1].B = cassi_system.system[ind_prism].materials[1]._lookup_material()
        cassi_system.system[ind_prism].materials[2].A, cassi_system.system[ind_prism].materials[2].B = cassi_system.system[ind_prism].materials[2]._lookup_material()
        cassi_system.system[ind_prism].materials[3].A, cassi_system.system[ind_prism].materials[3].B = cassi_system.system[ind_prism].materials[3]._lookup_material()

    return cassi_system, optim_params

    
if __name__ == "__main__":
    print("This module is not meant to be run directly. It is intended for use as part of a larger optical system optimization process.")
    
    from glass_catalog_process import create_mega_catalog

    glass_catalog_names = ['CDGM']

    glass_catalog = create_mega_catalog(glass_catalog_names)

    former_glass_catalog = {"vacuum":     [1.,       np.inf],
        "air":        [1.000293, np.inf],
        #"air":        [1., np.inf],
        "occluder":   [1.,       np.inf]
        }
    
    for i in range(len(glass_catalog)):
        name = glass_catalog.index[i]
        if name not in former_glass_catalog:
            nd = glass_catalog.loc[name, 'nd']
            vd = glass_catalog.loc[name, 'vd']
            sellmeier_coefs = glass_catalog.loc[name, 'Sellmeier Coefficients']
            # Add to former catalog
            former_glass_catalog[name.lower()] = [nd, vd] + list(sellmeier_coefs)
    
    mat_table = former_glass_catalog

    

    list_values = torch.zeros((len(mat_table), 2), dtype=torch.float32)
    list_names = []

    i = 0
    for key, value in mat_table.items():
        list_values[i, :] = torch.tensor([value[0], value[1]])
        list_names.append(key)
        i += 1

    filter = torch.logical_and((list_values[:,0] > 1.0004), (list_values[:,1] < 10e10))
    #list_values = list_values[filter]
    list_values, list_names = list_values[filter], [name for name, keep in zip(list_names, filter) if keep]
    
    

    loss, min_idx_glass = evaluate_glass_distance(torch.tensor([1.6204]), torch.tensor([60.34]), list_values)

    print("Minimum distance:", loss.item(), "at index:", min_idx_glass.item(), "for glass:", list_names[min_idx_glass.item()])
    
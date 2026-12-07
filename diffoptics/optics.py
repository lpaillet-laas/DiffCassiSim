from .basics import *
from .shapes import *
from scipy.interpolate import LSQBivariateSpline
import matplotlib.pyplot as plt
import pyvista as pv

import torch.nn.functional as nnF
import copy
import pathlib

from .blackbox_models import match_class


def tex(img_2d, size_2d, x, y, bmode=BoundaryMode.replicate): # texture indexing function
    if bmode is BoundaryMode.zero:
        raise NotImplementedError()
    elif bmode is BoundaryMode.replicate:
        x = torch.clamp(x, min=0, max=size_2d[0]-1)
        y = torch.clamp(y, min=0, max=size_2d[1]-1)
    elif bmode is BoundaryMode.symmetric:
        raise NotImplementedError()
    elif bmode is BoundaryMode.periodic:
        raise NotImplementedError()
    img = img_2d[x.flatten(), y.flatten()]
    return img.reshape(x.shape)

def tex4(img_2d, size_2d, x0, y0, bmode=BoundaryMode.replicate): # texture indexing four pixels
    _tex = lambda x, y : tex(img_2d, size_2d, x, y, bmode)
    s00 = _tex(  x0,   y0)
    s01 = _tex(  x0, 1+y0)
    s10 = _tex(1+x0,   y0)
    s11 = _tex(1+x0, 1+y0)
    return s00, s01, s10, s11


class Lensgroup(Endpoint):
    """
    The origin of the Lensgroup, which is a collection of multiple optical surfaces, is located at "origin".
    The Lensgroup can rotate freely around the x/y axes, and the rotation angles are defined as "theta_x", "theta_y", and "theta_z" (in degrees).
    
    In the Lensgroup's coordinate system, which is the object frame coordinate system, surfaces are arranged starting from "z = 0".
    There is a small 3D origin shift, called "shift", between the center of the surface (0,0,0) and the mount's origin.
    The sum of the shift and the origin is equal to the Lensgroup's origin.
    
    There are two configurations for ray tracing: forward and backward.
    - In the forward mode, rays begin at the surface with "d = 0" and propagate along the +z axis, e.g. from scene to image plane.
    - In the backward mode, rays begin at the surface with "d = d_max" and propagate along the -z axis, e.g. from image plane to scene.
    """
    def __init__(self, origin=np.zeros(3), shift=np.zeros(3), theta_x=0., theta_y=0., theta_z=0., rotation_order = 'xyz', device=torch.device('cpu')):
        self.origin = torch.tensor(origin, dtype=torch.float32, device=device) if not isinstance(origin, torch.Tensor) else origin.clone().detach().float().to(device)
        self.shift = torch.tensor(shift, dtype=torch.float32, device=device) if not isinstance(shift, torch.Tensor) else shift.clone().detach().float().to(device)
        self.theta_x = torch.tensor(np.asarray(theta_x), dtype=torch.float32, device=device)
        self.theta_y = torch.tensor(np.asarray(theta_y), dtype=torch.float32, device=device)
        self.theta_z = torch.tensor(np.asarray(theta_z), dtype=torch.float32, device=device)
        self.device = device

        self.rotation_order = rotation_order

        # Sequentials properties
        self.surfaces = []
        self.materials = []
        
        # Sensor properties
        self.pixel_size = 6.45 # [um]
        self.film_size = [640, 480] # [pixel]

        Endpoint.__init__(self, self._compute_transformation(), device)

        # TODO: in case you would like to render something in Mitsuba2 ...
        self.mts_prepared = False

    def load_file(self, filename: pathlib.Path, verbose=False):
        if ".zmx" in str(filename):
            surfaces, self.materials, catalogs = self.read_zmx(str(filename), verbose)
            d_last = surfaces[-1].d
            self.r_last = surfaces[-1].r
        else:
            self.surfaces, self.materials, self.r_last, d_last = self.read_lensfile(str(filename))
            catalogs = None
        
        self.catalogs = catalogs
        self.d_sensor = d_last + self.surfaces[-1].d
        self._sync()

    def load(self, surfaces: list, materials: list):
        self.surfaces = surfaces
        self.materials = materials
        self._sync()

    def _sync(self):
        for i in range(len(self.surfaces)):
            self.surfaces[i].to(self.device)
        self.aperture_ind = self._find_aperture()

    def update(self, _x=0.0, _y=0.0):
        self.to_world = self._compute_transformation(_x, _y)
        self.to_object = self.to_world.inverse()
    
    def _compute_transformation(self, _x=0.0, _y=0.0, _z=0.0):
        # we compute to_world transformation given the input positional parameters (angles)
        rotations = [None for _ in range(3)]
        for i, char in enumerate(self.rotation_order):
            if char == 'x':
                rotations[i] = rodrigues_rotation_matrix([1., 0., 0.], torch.deg2rad(self.theta_x + _x)).to(self.device)
            elif char == 'y':
                rotations[i] = rodrigues_rotation_matrix([0., 1., 0.], torch.deg2rad(self.theta_y+_y)).to(self.device)
            elif char == 'z':
                rotations[i] = rodrigues_rotation_matrix([0., 0., 1.], torch.deg2rad(self.theta_z+_z)).to(self.device)
        R = rotations[0] @ rotations[1] @ rotations[2]

        t = self.origin + R @ self.shift
        return Transformation(R, t)
    
    def _find_aperture(self):
        for i in range(len(self.surfaces)-1):
            if self.materials[i].A < 1.0003 and self.materials[i+1].A < 1.0003: # both are AIR
                return i

    @staticmethod
    def read_lensfile(self, filename):
        surfaces = []
        materials = []
        ds = [] # no use for now
        with open(filename) as file:
            line_no = 0
            d_total = 0.
            for line in file:
                if line_no < 2: # first two lines are comments; ignore them
                    line_no += 1 
                else:
                    ls = line.split()
                    surface_type, d, r = ls[0], float(ls[1]), float(ls[3])/2
                    roc = float(ls[2])
                    if roc != 0: roc = 1/roc
                    materials.append(Material(ls[4]))
                    
                    d_total += d
                    ds.append(d)

                    if surface_type == 'O': # object
                        d_total = 0.
                        ds.pop()
                    elif surface_type == 'X': # XY-polynomial
                        del roc
                        ai = []
                        for ac in range(5, len(ls)):
                            if ac == 5:
                                b = float(ls[5])
                            else:
                                ai.append(float(ls[ac]))
                        surfaces.append(XYPolynomial(r, d_total, J=3, ai=ai, b=b, device=self.device))
                    elif surface_type == 'B': # B-spline
                        del roc
                        ai = []
                        for ac in range(5, len(ls)):
                            if ac == 5:
                                nx = int(ls[5])
                            elif ac == 6:
                                ny = int(ls[6])
                            else:
                                ai.append(float(ls[ac]))
                        tx = ai[:nx+8]
                        ai = ai[nx+8:]
                        ty = ai[:ny+8]
                        ai = ai[ny+8:]
                        c  = ai
                        surfaces.append(BSpline(r, d, size=[nx, ny], tx=tx, ty=ty, c=c, device=self.device))
                    elif surface_type == 'M': # mixed-type of X and B
                        raise NotImplementedError()
                    elif surface_type == 'S': # aspheric surface
                        if len(ls) <= 5:
                            surfaces.append(Aspheric(r, d_total, roc, device=self.device))
                        else:
                            ai = []
                            for ac in range(5, len(ls)):
                                if ac == 5:
                                    conic = float(ls[5])
                                else:
                                    ai.append(float(ls[ac]))
                            surfaces.append(Aspheric(r, d_total, roc, conic, ai, device=self.device))
                    elif surface_type == 'A': # aperture
                        surfaces.append(Aspheric(r, d_total, roc, device=self.device))
                    elif surface_type == 'I': # sensor
                        d_total -= d
                        ds.pop()
                        materials.pop()
                        r_last = r
                        d_last = d
        return surfaces, materials, r_last, d_last

    def read_zmx(self, filename="./test.zmx", verbose=False):
        """Load the lens from .zmx file.
        Mostly comes from https://github.com/singer-yang/DeepLens
        
        filename (str): Name of the zmx file.
        verbose (bool): Whether to print imported materials."""
        # Read .zmx file
        try:
            with open(filename, "r", encoding="utf-8") as file:
                lines = file.readlines()
        except UnicodeDecodeError:
            with open(filename, "r", encoding="utf-16") as file:
                lines = file.readlines()

        # Iterate through the lines and extract SURF dict
        materials = [Material('air')]  # Start with air as the first material
        if verbose:
            print("Material : air")
        surfs_dict = {}
        current_surf = None
        catalogs = None
        for line in lines:
            if line.startswith("GCAT"):
                catalogs = line.strip('\n').split(' ')[1:]
            
            if line.startswith("SURF"):
                current_surf = int(line.split()[1])
                surfs_dict[current_surf] = {}
            
            elif current_surf is not None and line.strip() != "":
                if len(line.strip().split(maxsplit=1)) == 1:
                    continue
                else:
                    key, value = line.strip().split(maxsplit=1)
                    if key == "PARM":
                        new_key = "PARM" + value.split()[0]
                        new_value = value.split()[1]
                        surfs_dict[current_surf][new_key] = new_value
                    else:
                        surfs_dict[current_surf][key] = value
            
            elif line.startswith("FLOA") or line.startswith("ENPD"):
                if line.startswith("FLOA"):
                    self.float_enpd = True
                    self.enpd = None
                else:
                    self.float_enpd = False
                    self.enpd = float(line.split()[1])

        self.float_foclen = False
        self.float_hfov = False
        
        # Read the extracted data from each SURF
        self.surfaces = []
        d = 0.0
        for surf_idx, surf_dict in surfs_dict.items():
            if surf_idx > 0 and surf_idx < current_surf:
                # Lens surface parameters
                mat2 = (
                    (f"{surf_dict['GLAS'].split()[0]}"
                    if surf_dict['GLAS'].split()[0].lower() in Material().MATERIAL_TABLE.keys()
                    else f"{surf_dict['GLAS'].split()[3]}/{surf_dict['GLAS'].split()[4]}")
                    if "GLAS" in surf_dict
                    else "air"
                )
                if verbose:
                    print("Material :", mat2)
                materials.append(Material(mat2))
                surf_r = float(surf_dict["DIAM"].split()[0]) if "DIAM" in surf_dict else 1.0
                surf_c = float(surf_dict["CURV"].split()[0]) if "CURV" in surf_dict else 0.0
                surf_d_next = (
                    float(surf_dict["DISZ"].split()[0]) if "DISZ" in surf_dict else 0.0
                )
                #breakpoint()
                surf_conic = surf_dict.get("CONI", 0.0)
                surf_param2 = surf_dict.get("PARM2", 0.0)
                surf_param3 = surf_dict.get("PARM3", 0.0)
                surf_param4 = surf_dict.get("PARM4", 0.0)
                surf_param5 = surf_dict.get("PARM5", 0.0)
                surf_param6 = surf_dict.get("PARM6", 0.0)
                surf_param7 = surf_dict.get("PARM7", 0.0)
                surf_param8 = surf_dict.get("PARM8", 0.0)

                if surf_dict["TYPE"] == "STANDARD":
                    # Aperture
                    if surf_c == 0.0 and mat2 == "air":
                        s = Aperture(r=surf_r, d=d, device=self.device)

                    # Spherical surface
                    else:
                        s = Aspheric(c=surf_c, r=surf_r, d=d, ai = None, device=self.device)

                # Aspherical surface
                elif surf_dict["TYPE"] == "EVENASPH":
                    s = Aspheric(c=surf_c, r=surf_r, d=d, ai=[surf_param2, surf_param3, surf_param4, surf_param5, surf_param6, surf_param7, surf_param8], k=surf_conic, device=self.device)

                else:
                    print(f"Surface type {surf_dict['TYPE']} not implemented.")
                    continue

                self.surfaces.append(s)
                d += surf_d_next

            elif surf_idx == current_surf:
                # Image sensor
                self.r_sensor = float(surf_dict["DIAM"].split()[0])

            else:
                pass
        
        self.d_sensor = torch.tensor(d)
        #breakpoint()
        return self.surfaces, materials, catalogs

    def reverse(self):
        # reverse surfaces
        d_total = self.surfaces[-1].d
        for i in range(len(self.surfaces)):
            self.surfaces[i].d = d_total - self.surfaces[i].d
            self.surfaces[i].reverse()
        self.surfaces.reverse()
        
        # reverse materials
        self.materials.reverse()

    # ------------------------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------------------------
    def rms(self, ps, units=1, option='centroid', squared=False):
        ps = ps[...,:2] * units
        if option == 'centroid':
            ps_mean = torch.mean(ps, axis=0)
        ps = ps - ps_mean[None,...] # we now use normalized ps
        if squared:
            return torch.mean(torch.sum(ps**2, axis=-1)), ps/units
        else:
            return torch.sqrt(torch.mean(torch.sum(ps**2, axis=-1))), ps/units

    def spot_diagram(self, ps, show=True, xlims=None, ylims=None, color='b.', savepath=None, normalize=True):
        """
        Plot spot diagram.
        """
        units = 1
        spot_rms = float(self.rms(ps, units)[0])
        ps = ps.cpu().detach().numpy()[...,:2]
        if normalize:
            ps_mean = np.mean(ps, axis=0) # centroid
            ps = ps - ps_mean[None,...] # we now use normalized ps
        
        fig = plt.figure()
        ax = plt.axes()
        ax.plot(ps[...,1], ps[...,0], color)
        plt.gca().set_aspect('equal', adjustable='box')

        if xlims is not None:
            plt.xlim(*xlims)
        if ylims is not None:
            plt.ylim(*ylims)
        ax.set_aspect(1./ax.get_data_ratio())
        units_str = '[mm]'
        plt.xlabel('x ' + units_str)
        plt.ylabel('y ' + units_str)
        plt.xticks(np.linspace(xlims[0], xlims[1], 11))
        plt.yticks(np.linspace(ylims[0], ylims[1], 11))
        # plt.grid(True)

        if savepath is not None:
            fig.savefig(savepath, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        
        return spot_rms
    
    def split(self, combine_flags=None):
        """
        Split a lensgroup into several smaller lensgroups.
        """
        def create_lens(indices):
            d = float(self.surfaces[indices[0]].d.cpu().detach().numpy())
            lens = Lensgroup(
                origin=np.array([0.0,0.0,d]), #_compute_transformation
                shift=np.zeros(3), 
                theta_x=0.0,
                theta_y=0.0,
                theta_z=0.0,
                device=self.device
            )
            lens.load( # here we make a deep copy to make a copy for every surface & material
                copy.deepcopy([self.surfaces[j] for j in indices]),
                copy.deepcopy([self.materials[j] for j in indices + [indices[-1]+1]])
            )
            # de-center the surfaces
            for i in range(len(lens.surfaces)):
                lens.surfaces[i].d = lens.surfaces[i].d - d
            return lens
        
        lenses = []
        indices = []
        k = 0
        for i in range(len(self.surfaces)):
            if self.materials[i].A < 1.0003: # AIR
                if i > 0: # ends of a lensgroup
                    if combine_flags is not None:
                        k += 1
                        if combine_flags[k]: # skip this one
                            indices.append(i)
                            continue
                        else:
                            lenses.append(create_lens(indices))
                            indices = []
                    else:
                        lenses.append(create_lens(indices))
                        indices = []
                indices.append(i)
            else:
                indices.append(i)

        # end of a lensgroup
        lenses.append(create_lens(indices))
        
        return lenses
    # ------------------------------------------------------------------------------------
    
    # ------------------------------------------------------------------------------------
    # IO and visualizations
    # ------------------------------------------------------------------------------------
    def draw_points(self, ax, options, seq=range(3)):
        for surface in self.surfaces:
            points_world = self._generate_points(surface)
            ax.plot(points_world[seq[0]], points_world[seq[1]], points_world[seq[2]], options)

    def get_lines_from_plot_setup2D(self, with_sensor=True):
        lines = []

        # to world coordinate
        def plot(lines: list, surface_id, z, x):
            p = self.to_world.transform_point(
                torch.stack(
                    (x, torch.zeros_like(x, device=self.device), z), axis=-1
                )
            ).cpu().detach().numpy()
            lines.append({'z': p[...,2], 'x': p[...,0], 'id': surface_id})

        def draw_aperture(lines: list, surface, surface_id):
            N = 3
            d = surface.d.cpu()
            R = surface.r
            APERTURE_WEDGE_LENGTH = 0.05 * R # [mm]
            APERTURE_WEDGE_HEIGHT = 0.15 * R # [mm]

            # wedge length
            z = torch.linspace(d - APERTURE_WEDGE_LENGTH, d + APERTURE_WEDGE_LENGTH, N, device=self.device)
            x = -R * torch.ones(N, device=self.device)
            plot(lines, surface_id, z, x)
            x = R * torch.ones(N, device=self.device)
            plot(lines, surface_id, z, x)
            
            # wedge height
            z = d * torch.ones(N, device=self.device)
            x = torch.linspace(R, R+APERTURE_WEDGE_HEIGHT, N, device=self.device)
            plot(lines, surface_id, z, x)
            x = torch.linspace(-R-APERTURE_WEDGE_HEIGHT, -R, N, device=self.device)
            plot(lines, surface_id, z, x)

        if len(self.surfaces) == 1: # if there is only one surface, then it has to be the aperture
            draw_aperture(lines, self.surfaces[0], 0)
        else:
            # draw sensor plane
            if with_sensor == True:
                try:
                    tmpr, tmpdd = self.r_last, self.d_sensor
                except AttributeError:
                    with_sensor = False

            if with_sensor:
                self.surfaces.append(Aspheric(self.r_last, self.d_sensor, 0.0))

            # draw surface
            for i, s in enumerate(self.surfaces):
                # find aperture
                if i < len(self.surfaces)-1:
                    if self.materials[i].A < 1.0003 and self.materials[i+1].A < 1.0003: # both are AIR
                        draw_aperture(lines, s, i)
                        continue
                r = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device) # aperture sampling
                z = s.surface_with_offset(r, torch.zeros(len(r), device=self.device))
                plot(lines, i, z, r)
            
            # draw boundary
            s_prev = []
            for i, s in enumerate(self.surfaces):
                if self.materials[i].A < 1.0003: # AIR
                    s_prev = s
                else:
                    r_prev = s_prev.r
                    r = s.r
                    sag_prev = s_prev.surface_with_offset(r_prev, 0.0)
                    sag      = s.surface_with_offset(r, 0.0)
                    z = torch.stack((sag_prev, sag))
                    x = torch.tensor(np.array([r_prev, r], dtype=torch.float)).to(self.device)
                    plot(lines, i, z, x)
                    plot(lines, i, z,-x)
                    s_prev = s
            
            # remove sensor plane
            if with_sensor:
                self.surfaces.pop()

        return lines

    def plot_setup2D(self, ax=None, fig=None, show=True, color='k', with_sensor=True):
        """
        Plot elements in 2D.
        """
        if ax is None and fig is None:
            fig, ax = plt.subplots(figsize=(8,6))
        elif ax is None:
            ax = fig.add_subplot(111)
        #else: show=False
        # to world coordinate
        def plot(ax, z, x, color, linestyle='-'):
            p = self.to_world.transform_point(
                torch.stack(
                    (x, torch.zeros_like(x, device=self.device), z), dim=-1
                )
            ).cpu().detach().numpy()
            ax.plot(p[...,2] if isinstance(p, np.ndarray) else p[..., 2].value, p[...,0] if isinstance(p, np.ndarray) else p[..., 0].value, color, linestyle=linestyle)

        def draw_aperture(ax, surface, color):
            N = 3
            d = surface.d.cpu()
            R = surface.r
            APERTURE_WEDGE_LENGTH = 0.05 * R # [mm]
            APERTURE_WEDGE_HEIGHT = 0.15 * R # [mm]

            # wedge length
            z = torch.linspace(d - APERTURE_WEDGE_LENGTH, d + APERTURE_WEDGE_LENGTH, N, device=self.device)
            x = -R * torch.ones(N, device=self.device)
            plot(ax, z, x, color)
            x = R * torch.ones(N, device=self.device)
            plot(ax, z, x, color)
            
            # wedge height
            z = d * torch.ones(N, device=self.device)
            x = torch.linspace(R, R+APERTURE_WEDGE_HEIGHT, N, device=self.device)
            plot(ax, z, x, color)
            x = torch.linspace(-R-APERTURE_WEDGE_HEIGHT, -R, N, device=self.device)
            plot(ax, z, x, color)

        if len(self.surfaces) == 1: # if there is only one surface, then it's either the aperture or special cases
            s = self.surfaces[0]
            if with_sensor:
                try:
                    self.surfaces.append(ThinLens(self.r_last, self.d_sensor, 0.0))
                except AttributeError:
                    with_sensor = False

            if isinstance(s, ThinLens):
                xyz = self.to_world.transform_point(
                                            torch.stack(
                                                (torch.tensor([s.r], dtype=torch.float, device=self.device), torch.zeros(1, device=self.device), torch.tensor([s.d], dtype=torch.float, device=self.device)), axis=-1)).cpu()
                xyz_text = self.to_world.transform_point(
                                            torch.stack(
                                                (torch.tensor([-s.r], dtype=torch.float, device=self.device), torch.zeros(1, device=self.device), torch.tensor([s.d], dtype=torch.float, device=self.device)), axis=-1)).cpu()
                annot = ax.annotate('', xy=(xyz[-1], xyz[0]), xytext=(xyz_text[-1], xyz_text[0]), arrowprops=dict(arrowstyle='<->', color='black'), annotation_clip=False)
                annot.arrow_patch.set_clip_box(ax.bbox)
                r = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device) # aperture sampling
                z = s.surface_with_offset(r, torch.zeros(len(r), device=self.device))
                plot(ax, z, r, color)

                if with_sensor:
                    r = torch.linspace(-self.surfaces[1].r, self.surfaces[1].r, self.surfaces[1].APERTURE_SAMPLING, device=self.device) # aperture sampling
                    z = self.surfaces[1].surface_with_offset(r, torch.zeros(len(r), device=self.device))
                    plot(ax, z, r, color)
            elif isinstance(s, Mirror):
                r = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device) # aperture sampling
                z = s.surface_with_offset(r, torch.zeros(len(r), device=self.device))
                plot(ax, z, r, color)
            elif isinstance(s, Blackbox):
                r = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device) # aperture sampling
                z = s.surface_with_offset(r, torch.zeros(len(r), device=self.device))
                z_last = s.surface_with_offset_end(r, torch.zeros(len(r), device=self.device))
                z_start_plane = s.surface_with_offset_start_plane(r, torch.zeros(len(r), device=self.device))
                z_end_plane = s.surface_with_offset_end_plane(r, torch.zeros(len(r), device=self.device))
                plot(ax, z, r, color)
                plot(ax, z_last, r, color)
                plot(ax, z_start_plane, r, color, linestyle='--')
                plot(ax, z_end_plane, r, color, linestyle='--')

                # check if is tensor
                r = s.r.to(self.device) if torch.is_tensor(s.r) else torch.tensor(s.r, dtype=torch.float, device=self.device)

                sag      = s.surface_with_offset(r, 0.0)
                sag = sag.squeeze()

                sag_next = s.surface_with_offset_end(r, 0.0)
                sag_next = sag_next.squeeze()
                z = torch.stack((sag, sag_next))
                x = torch.stack((r, r))
                plot(ax, z, x, color)
                plot(ax, z,-x, color)
                s_prev = s

            else:
                draw_aperture(ax, self.surfaces[0], color)
            if with_sensor:
                self.surfaces.pop()
        else:
            # draw sensor plane
            if with_sensor:
                try:
                    self.surfaces.append(ThinLens(self.r_last, self.d_sensor, 0.0))
                except AttributeError:
                    with_sensor = False

            # draw surface
            for i, s in enumerate(self.surfaces):
                # find aperture
                if i < len(self.surfaces)-1 and not (isinstance(s, ThinLens) or isinstance(s, Mirror) or isinstance(s, Blackbox)):
                    if self.materials[i].A < 1.0003 and self.materials[i+1].A < 1.0003: # both are AIR
                        draw_aperture(ax, s, color)
                        continue
                if isinstance(s, ThinLens):
                    stack_tuple = (torch.tensor([s.r if not hasattr(s.r, 'value') else s.r.value]) , torch.zeros(1, dtype=torch.float32), torch.tensor([s.d if not hasattr(s.d, 'value') else s.d.value]))

                    stack_tuple_neg = (torch.tensor([-s.r]) if not hasattr(s.r, 'value') else -s.r, torch.zeros(1, dtype=torch.float32), torch.tensor([s.d]) if not hasattr(s.d, 'value') else s.d)

                    xyz = self.to_world.transform_point(
                                            torch.stack(stack_tuple
                                                , dim=-1).to(self.device))
                    xyz_text = self.to_world.transform_point(
                                                torch.stack(
                                                    stack_tuple_neg, dim=-1).to(self.device))
                    if with_sensor and i != len(self.surfaces)-1:
                        annot = ax.annotate('', xy=(xyz[-1], xyz[0]), xytext=(xyz_text[-1], xyz_text[0]), arrowprops=dict(arrowstyle='<->', color='black'), annotation_clip=False)
                        annot.arrow_patch.set_clip_box(ax.bbox)
                r = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device) # aperture sampling
                z = s.surface_with_offset(r, torch.zeros(r.shape[0], device=self.device))
                plot(ax, z, r, color)
                if isinstance(s, Blackbox):
                    z_last = s.surface_with_offset_end(r, torch.zeros(len(r), device=self.device))
                    z_start_plane = s.surface_with_offset_start_plane(r, torch.zeros(len(r), device=self.device))
                    z_end_plane = s.surface_with_offset_end_plane(r, torch.zeros(len(r), device=self.device))
                    plot(ax, z_last, r, color)
                    plot(ax, z_start_plane, r, color, linestyle='--')
                    plot(ax, z_end_plane, r, color, linestyle='--')

            # draw boundary
            s_prev = []
            for i, s in enumerate(self.surfaces):
                if self.materials[i].A < 1.0003: # AIR
                    s_prev = s
                else:
                    r_prev = s_prev.r
                    r = s.r
                    
                    if isinstance(s_prev, Blackbox):
                        sag_prev = s_prev.surface_with_offset_end(r_prev, 0.0)
                    else:
                        sag_prev = s_prev.surface_with_offset(r_prev, 0.0)

                    sag      = s.surface_with_offset(r, 0.0)
                    
                    sag_prev = sag_prev.squeeze()
                    sag = sag.squeeze()
                    z = torch.stack((sag_prev, sag))
                    x = torch.tensor(np.array([r_prev, r]), dtype=torch.float).to(self.device)
                    plot(ax, z, x, color)
                    plot(ax, z,-x, color)

                    if isinstance(s_prev, Blackbox):
                        r_prev = r_prev if torch.is_tensor(r_prev) else torch.tensor(r_prev, dtype=torch.float, device=self.device)
                        sag_next = s_prev.surface_with_offset_end(r_prev, 0.0)
                        sag_next = sag_next.squeeze()
                        z = torch.stack((sag, sag_next))
                        x = torch.tensor(np.array([r, r]), dtype=torch.float).to(self.device)
                        plot(ax, z, x, color)
                        plot(ax, z,-x, color)

                    s_prev = s
            
            # remove sensor plane
            if with_sensor:
                self.surfaces.pop()

        plt.gca().set_aspect('equal', adjustable='box')
        plt.xlabel('z [mm]')
        plt.ylabel('r [mm]')
        plt.title("Layout 2D")
        if show: plt.show()
        return ax, fig

    # TODO: modify the tracing part to include oss
    def plot_raytraces(self, oss, ax=None, fig=None, color='b-', linewidth=1.0, show=True, p=None, valid_p=None, with_sensor=True, plot_setup=True):
        """
        Plot all ray traces (oss).
        """
        """ if ax is None and fig is None:
            ax, fig = self.plot_setup2D(show=False)
        else:
            show=False """
        if plot_setup:
            ax, fig = self.plot_setup2D(ax=ax, fig=fig, show=False, with_sensor=with_sensor)
        for i, os in enumerate(oss):
            o = torch.tensor(np.array(os), dtype=torch.float).to(self.device)
            x = o[...,0]
            z = o[...,2]

            # to world coordinate
            o = self.to_world.transform_point(
                torch.stack(
                    (x, torch.zeros_like(x, device=self.device), z), axis=-1
                )
            )

            o = o.cpu().detach().numpy()
            z = o[...,2].flatten()
            x = o[...,0].flatten()

            if p is not None and valid_p is not None:
                if valid_p[i]:
                    x = np.append(x, p[i,0])
                    z = np.append(z, p[i,2])

            ax.plot(z, x, color, linewidth=linewidth)
        if show: plt.show()
        #else: plt.close()
        return ax, fig

    def plot_setup3D_with_trace(self, views, wavelength, M=2, R=None, entrance_pupil=True):
        if R is None:
            R = self.surfaces[0].r
        colors_list = 'bgrymck'
        ax, fig = self.plot_setup2D(show=False)

        for i, view in enumerate(views):
            ray = self.sample_ray_2D(R, wavelength, view=view, M=M, entrance_pupil=entrance_pupil)
            ps, oss = self.trace_to_sensor_r(ray)
            ax, fig = self.plot_raytraces(oss, ax=ax, fig=fig, color=colors_list[i])

        # fig.show()
        return ax, fig

    def plot_setup3D(self, block = [], with_sensor = False):
        #else: show=False
        # to world coordinate
        def true_coords(x, y, z):
            p = self.to_world.transform_point(
                torch.stack(
                    (x, y, z), axis=-1
                )
            ).cpu().detach().numpy()
            return p[..., 0], p[..., 1], p[..., 2]

        def draw_aperture(surface):
            if surface.is_square: 
                x = torch.tensor([-s.r, s.r, s.r, -s.r], dtype=torch.float, device=self.device)
                y = torch.tensor([-s.r, -s.r, s.r, s.r], dtype=torch.float, device=self.device)
                z = surface.surface_with_offset(x, y)
                x, y, z = true_coords(x, y, z)
                block.append(pv.Spline(np.column_stack((x, y, z))))
            else:
                theta = torch.linspace(0, 2 * np.pi, 100, device=self.device)
                x = s.r * torch.cos(theta)
                y = s.r * torch.sin(theta)
                z = surface.surface_with_offset(x, y)
                x, y, z = true_coords(x, y, z)
                block.append(pv.Spline(np.column_stack((x, y, z))))

        # draw sensor plane
        if with_sensor:
            try:
                self.surfaces.append(FakeScreen(self.r_last, self.d_sensor, is_square = 'True'))
            except AttributeError:
                with_sensor = False

        # draw surface
        for i, s in enumerate(self.surfaces):
            # find aperture
            if not (isinstance(s, ThinLens) or isinstance(s, Mirror) or isinstance(s, FakeScreen) or isinstance(s, Blackbox)):
                if self.materials[i].A < 1.0003 and self.materials[i+1].A < 1.0003: # both are AIR
                    draw_aperture(s)
                    continue

            x = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING if not isinstance(s , ThinLenslet) else s.APERTURE_SAMPLING//5, device=self.device)
            y = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING if not isinstance(s , ThinLenslet) else s.APERTURE_SAMPLING//5, device=self.device)
            
            x, y = torch.meshgrid(x, y, indexing='xy')

            if not s.is_square:
                _x = x[x**2 + y**2 <= s.r**2]
                _y = y[x**2 + y**2 <= s.r**2]
                x = _x
                y = _y

            z = s.surface_with_offset(x, y)
            
            x, y, z = true_coords(x, y, z)
            block.append(pv.StructuredGrid(x, y, z))

            if isinstance(s, ThinLenslet):
                # draw the lenslet
                x = torch.linspace(-s.r0.item() + s.c0[0].item(), s.r0.item() + s.c0[0].item(), s.APERTURE_SAMPLING, device=self.device)
                y = torch.linspace(-s.r0.item() + s.c0[1].item(), s.r0.item() + s.c0[1].item(), s.APERTURE_SAMPLING, device=self.device)
                
                x, y = torch.meshgrid(x, y, indexing='xy')

                if not s.is_square:
                    _x = x[(x-s.c0[0])**2 + (y-s.c0[1])**2 <= s.r0**2]
                    _y = y[(x-s.c0[0])**2 + (y-s.c0[1])**2 <= s.r0**2]
                    x = _x
                    y = _y

                z = s.surface_with_offset(x, y)
                
                x, y, z = true_coords(x, y, z)
                block.append(pv.StructuredGrid(x, y, z))
            elif isinstance(s, Blackbox):
                x = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device)
                y = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device)
                
                x, y = torch.meshgrid(x, y, indexing='xy')

                if not s.is_square:
                    _x = x[x**2 + y**2 <= s.r**2]
                    _y = y[x**2 + y**2 <= s.r**2]
                    x = _x
                    y = _y

                z = s.surface_with_offset_end(x, y)
            
                x, y, z = true_coords(x, y, z)
                block.append(pv.StructuredGrid(x, y, z))

                x_plane = torch.linspace(-s.r, s.r, 5, device=self.device)
                y_plane = torch.linspace(-s.r, s.r, 5, device=self.device)
                
                x_plane, y_plane = torch.meshgrid(x_plane, y_plane, indexing='xy')

                if not s.is_square:
                    _x = x_plane[x_plane**2 + y_plane**2 <= s.r**2]
                    _y = y_plane[x_plane**2 + y_plane**2 <= s.r**2]
                    x_plane = _x
                    y_plane = _y

                z = s.surface_with_offset_start_plane(x_plane, y_plane)
            
                x, y, z = true_coords(x_plane, y_plane, z)
                block.append(pv.StructuredGrid(x, y, z))

                z = s.surface_with_offset_end_plane(x_plane, y_plane)
            
                x, y, z = true_coords(x_plane, y_plane, z)
                block.append(pv.StructuredGrid(x, y, z))

        # remove sensor plane
        if with_sensor:
            self.surfaces.pop()
        
        return block
    
    def plot_frame3D(self, block = []):
        def true_coords(x, y, z):
            p = self.to_world.transform_point(
                torch.stack(
                    (x, y, z), axis=-1
                )
            ).cpu().detach().numpy()
            return p[..., 0], p[..., 1], p[..., 2]

        if (len(self.surfaces) <= 1 and not isinstance(self.surfaces[0], Blackbox)):
            return block
        else:
            x_top, y_top, x_bottom, y_bottom, z_top, z_bottom = None, None, None, None, None, None
            for i, s in enumerate(self.surfaces):
                # find aperture
                if i < len(self.surfaces)-1 and not (isinstance(s, ThinLens) or isinstance(s, Mirror) or isinstance(s, Blackbox)):
                    if self.materials[i].A < 1.0003 and self.materials[i+1].A < 1.0003: # both are AIR
                        #draw_aperture(ax, s, color)
                        continue
                
                x_top_i = torch.tensor([s.r], dtype=torch.float, device = self.device)
                x_bottom_i = torch.tensor([-s.r], dtype=torch.float, device = self.device)
                y = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device)

                # generate the top and bottom x y mesh
                if not s.is_square:
                    x_top_i, y_top_i = torch.meshgrid(x_top_i, torch.tensor([0.], device=self.device), indexing='xy')
                    x_bottom_i, y_bottom_i = torch.meshgrid(x_bottom_i, torch.tensor([0.], device=self.device), indexing='xy')
                else:
                    x_top_i, y_top_i = torch.meshgrid(x_top_i, y, indexing='xy')
                    x_bottom_i, y_bottom_i = torch.meshgrid(x_bottom_i, y, indexing='xy')

                # calculate the z coordinates on the mesh
                z_top_i = s.surface_with_offset(x_top_i, y_top_i)
                z_bottom_i = s.surface_with_offset(x_bottom_i, y_bottom_i)
                                
                # transform to world coordinates
                x_bottom_i, y_bottom_i, z_bottom_i = true_coords(x_bottom_i, y_bottom_i, z_bottom_i)
                x_top_i, y_top_i, z_top_i = true_coords(x_top_i, y_top_i, z_top_i)

                if len(x_bottom_i.shape) == 0:
                    axis = (0, 1)
                elif len(x_bottom_i.shape) == 1:
                    axis = 1
                
                # expand dimensions if necessary
                if len(x_bottom_i.shape) <= 1:
                    x_bottom_i = np.expand_dims(x_bottom_i, axis=axis)
                    x_top_i = np.expand_dims(x_top_i, axis=axis)
                    y_bottom_i = np.expand_dims(y_bottom_i, axis=axis)
                    y_top_i = np.expand_dims(y_top_i, axis=axis)
                    z_bottom_i = np.expand_dims(z_bottom_i, axis=axis)
                    z_top_i = np.expand_dims(z_top_i, axis=axis)

                # concatenate the coordinates
                if x_top is None:
                    x_top = x_top_i
                    y_top = y_top_i
                    x_bottom = x_bottom_i
                    y_bottom = y_bottom_i
                    z_top = z_top_i
                    z_bottom = z_bottom_i
                else:
                    x_top = np.concatenate((x_top, x_top_i), axis=1)
                    y_top = np.concatenate((y_top, y_top_i), axis=1)
                    x_bottom = np.concatenate((x_bottom, x_bottom_i), axis=1)
                    y_bottom = np.concatenate((y_bottom, y_bottom_i), axis=1)
                    z_top = np.concatenate((z_top, z_top_i), axis=1)
                    z_bottom = np.concatenate((z_bottom, z_bottom_i), axis=1)

                if isinstance(s, Blackbox):
                    x_top_i = torch.tensor([s.r], dtype=torch.float, device = self.device)
                    x_bottom_i = torch.tensor([-s.r], dtype=torch.float, device = self.device)
                    y = torch.linspace(-s.r, s.r, s.APERTURE_SAMPLING, device=self.device)

                    # generate the top and bottom x y mesh
                    if not s.is_square:
                        x_top_i, y_top_i = torch.meshgrid(x_top_i, torch.tensor([0.], device=self.device), indexing='xy')
                        x_bottom_i, y_bottom_i = torch.meshgrid(x_bottom_i, torch.tensor([0.], device=self.device), indexing='xy')
                    else:
                        x_top_i, y_top_i = torch.meshgrid(x_top_i, y, indexing='xy')
                        x_bottom_i, y_bottom_i = torch.meshgrid(x_bottom_i, y, indexing='xy')

                    # calculate the z coordinates on the mesh
                    z_top_i = s.surface_with_offset_end(x_top_i, y_top_i)
                    z_bottom_i = s.surface_with_offset_end(x_bottom_i, y_bottom_i)
                    
                    # transform to world coordinates
                    x_bottom_i, y_bottom_i, z_bottom_i = true_coords(x_bottom_i, y_bottom_i, z_bottom_i)
                    x_top_i, y_top_i, z_top_i = true_coords(x_top_i, y_top_i, z_top_i)

                    if len(x_bottom_i.shape) == 0:
                        axis = (0, 1)
                    elif len(x_bottom_i.shape) == 1:
                        axis = 1
                    
                    # expand dimensions if necessary
                    if len(x_bottom_i.shape) <= 1:
                        x_bottom_i = np.expand_dims(x_bottom_i, axis=axis)
                        x_top_i = np.expand_dims(x_top_i, axis=axis)
                        y_bottom_i = np.expand_dims(y_bottom_i, axis=axis)
                        y_top_i = np.expand_dims(y_top_i, axis=axis)
                        z_bottom_i = np.expand_dims(z_bottom_i, axis=axis)
                        z_top_i = np.expand_dims(z_top_i, axis=axis)

                    # concatenate the coordinates
                    x_top = np.concatenate((x_top, x_top_i), axis=1)
                    y_top = np.concatenate((y_top, y_top_i), axis=1)
                    x_bottom = np.concatenate((x_bottom, x_bottom_i), axis=1)
                    y_bottom = np.concatenate((y_bottom, y_bottom_i), axis=1)
                    z_top = np.concatenate((z_top, z_top_i), axis=1)
                    z_bottom = np.concatenate((z_bottom, z_bottom_i), axis=1)

            block.append(pv.StructuredGrid(x_top, y_top, z_top))
            block.append(pv.StructuredGrid(x_bottom, y_bottom, z_bottom))

            return block
    
    def add_lines_to_plotter_from_oss(self, oss, plotter, color='b', linewidth=1, label=None):
        for j, os in enumerate(oss):
            o = torch.tensor(np.array(os), dtype=torch.float).to(self.device)
            x = o[...,0]
            y = o[...,1]
            z = o[...,2]

            # to world coordinate
            o = self.to_world.transform_point(
                torch.stack(
                    (x, y, z), axis=-1
                )
            )

            o = o.cpu().detach().numpy()
            z = o[...,2].flatten()
            y = o[...,1].flatten()
            x = o[...,0].flatten()

            lines = np.stack((x, y, z), axis=1)
            plotter.add_lines(lines, color=color, width=linewidth, connected = True, label=label)
    
    def plot_setup3D_with_trace(self, views, wavelength, M=2, R=None, entrance_pupil=True):
        if R is None:
            R = self.surfaces[0].r
        colors_list = 'bgrymck'
        pl = pv.Plotter()

        block = []

        block = self.plot_setup3D(block, True)

        actor, mapper = pl.add_composite(pv.MultiBlock(block))

        for i, view in enumerate(views):
            ray = self.sample_ray_2D(R, wavelength, view=view, M=M, entrance_pupil=entrance_pupil)
            ps, oss = self.trace_to_sensor_r(ray)
            self.add_lines_to_plotter_from_oss(oss, pl, color=colors_list[i])

        # pl.show_axes()
        # #pl.enable_zoom_style()
        # print("Consult https://docs.pyvista.org/api/plotting/plotting for more information on keyboard shortcuts and mouse controls.")

        # pl.show(cpos = 'zx')
        return pl

    # ------------------------------------------------------------------------------------
    
    # ------------------------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------------------------
    def calc_entrance_pupil(self, view=0.0, R=None):
        angle = np.radians(np.asarray(view))
        
        # maximum radius input
        if R is None:
            with torch.no_grad():
                sag = self.surfaces[0].surface(self.surfaces[0].r, 0.0)
                R = np.tan(angle) * sag + self.surfaces[0].r # [mm]
                R = R.item()

        APERTURE_SAMPLING = 101
        x, y = torch.meshgrid(
            torch.linspace(-R, R, APERTURE_SAMPLING, device=self.device),
            torch.linspace(-R, R, APERTURE_SAMPLING, device=self.device),
            indexing='ij'
        )

        # generate rays and find valid map
        ones = torch.ones_like(x)
        zeros = torch.zeros_like(x)
        o = torch.stack((x,y,zeros), axis=2)
        d = torch.stack((
            np.sin(angle)*ones,
            zeros,
            np.cos(angle)*ones), axis=-1
        )
        ray = Ray(o, d, torch.tensor([580.0], dtype=torch.float).to(self.device), device=self.device)
        valid_map = self.trace_valid(ray)

        # find bounding box
        xs, ys = x[valid_map], y[valid_map]

        return valid_map, xs, ys

    def sample_ray(self, wavelength, view=0.0, M=15, R=None, shift_x=0., shift_y=0., sampling='grid', entrance_pupil=False):
        angle = np.radians(np.asarray(view))
        
        # maximum radius input
        if R is None:
            with torch.no_grad():
                sag = self.surfaces[0].surface(self.surfaces[0].r, 0.0)
                R = np.tan(angle) * sag + self.surfaces[0].r # [mm]
                R = R.item()

        if entrance_pupil:
            xs, ys = self.calc_entrance_pupil(view, R)[1:]
            if sampling == 'grid':
                x, y = torch.meshgrid(
                    torch.linspace(xs.min(), xs.max(), M, device=self.device),
                    torch.linspace(ys.min(), ys.max(), M, device=self.device),
                    indexing='ij'
                )
            elif sampling == 'radial':
                R = np.minimum(xs.max() - xs.min(), ys.max() - ys.min())
                r = torch.linspace(0, R, M, device=self.device)
                theta = torch.linspace(0, 2*np.pi, M+1, device=self.device)[0:M]
                x = xs.mean() + r[None,...] * torch.cos(theta[...,None])
                y = ys.mean() + r[None,...] * torch.sin(theta[...,None])
        else:
            if sampling == 'grid':
                x, y = torch.meshgrid(
                    torch.linspace(-R, R, M, device=self.device),
                    torch.linspace(-R, R, M, device=self.device),
                    indexing='xy' # ij in original code
                )
            elif sampling == 'radial':
                r = torch.linspace(0, R, M, device=self.device)
                theta = torch.linspace(0, 2*np.pi, M+1, device=self.device)[0:M]
                x = r[None,...] * torch.cos(theta[...,None])
                y = r[None,...] * torch.sin(theta[...,None])

        p = 2*R / M
        x = x + p * shift_x
        y = y + p * shift_y

        o = torch.stack((x,y,torch.zeros_like(x, device=self.device)), axis=2)
        d = torch.stack((
            np.sin(angle)*torch.ones_like(x),
            torch.zeros_like(x),
            np.cos(angle)*torch.ones_like(x)), axis=-1
        )
        return Ray(o, d, wavelength, device=self.device)
    
    # TODO: merge `sample_ray_fullfield` with `sample_ray`
    def sample_ray_fullfield(self, wavelength, view_xy=[0.0,0.0], M=15, R=None, shift_xy=[0.,0.], sampling='grid'):
        angle_xy = torch.tensor(np.radians(np.asarray(view_xy)), dtype=torch.float).to(self.device)
        if sampling == 'grid':
            x, y = torch.meshgrid(
                torch.linspace(-R, R, M, device=self.device),
                torch.linspace(-R, R, M, device=self.device),
                indexing='ij'
            )
        elif sampling == 'radial':
            r = torch.linspace(0, R, M, device=self.device)
            theta = torch.linspace(0, 2*np.pi, M+1, device=self.device)[0:M]
            x = r[None,...] * torch.cos(theta[...,None])
            y = r[None,...] * torch.sin(theta[...,None])

        p = 2*R / M
        x = x + p * shift_xy[0]
        y = y + p * shift_xy[1]

        o = torch.stack((x,y,torch.zeros_like(x, device=self.device)), axis=2)
        d = torch.stack((
            torch.sin(angle_xy[0])*torch.ones_like(x),
            torch.sin(angle_xy[1])*torch.ones_like(x),
            torch.cos(angle_xy[0])*torch.cos(angle_xy[1])*torch.ones_like(x)), axis=-1
        )
        return Ray(o, d, wavelength, device=self.device)

    def sample_ray_2D(self, R, wavelength, view=0.0, M=15, shift_x=0., entrance_pupil=False):
        if entrance_pupil:
            # x_up, x_down, x_center = self.find_ray_2D(view=view)
            xs = self.calc_entrance_pupil(view=view)[1]
            x_up = xs.min()
            x_down = xs.max()
            x_center = xs.mean()

            x = torch.hstack((
                torch.linspace(x_down, x_center, M+1, device=self.device)[:M],
                torch.linspace(x_center, x_up, M+1, device=self.device),
            ))
        else:
            x = torch.linspace(-R, R, M, device=self.device)
        p = 2*R / M
        x = x + p * shift_x

        ones = torch.ones_like(x)
        zeros = torch.zeros_like(x)
        
        o = torch.stack((x,zeros,zeros), axis=1)
        angle = torch.tensor(np.asarray(np.radians(view)), dtype=torch.float).to(self.device)
        d = torch.stack((
            torch.sin(angle)*ones,
            zeros,
            torch.cos(angle)*ones), axis=-1
        )
        return Ray(o, d, wavelength, device=self.device)
    
    def find_ray_2D(self, view=0.0, y=0.0):
        """
        This function finds chief and marginal rays at a specific view.
        """
        wavelength = torch.tensor([589.3], dtype=torch.float).to(self.device)
        R_aperture = self.surfaces[self.aperture_ind].r
        angle = np.radians(view)
        d = torch.tensor(np.stack((
            np.sin(angle),
            y,
            np.cos(angle)), axis=-1
        ), dtype=torch.float).to(self.device)

        def find_x(alpha=1.0): # TODO: does not work for wide-angle lenses!
            x = - np.tan(angle) * self.surfaces[self.aperture_ind].d.cpu().detach().numpy()
            is_converge = False
            for k in range(30):
                o = torch.tensor([x, y, 0.0], dtype=torch.float)
                ray = Ray(o, d, wavelength, device=self.device)
                ray_final, valid = self.trace(ray, stop_ind=self.aperture_ind)[:2]
                x_aperture = ray_final.o[0].cpu().detach().numpy()
                diff = 0.0 - x_aperture
                if np.abs(diff) < 0.001:
                    print('`find_x` converges!')
                    is_converge = True
                    break
                if valid:
                    x_last = x
                    if diff > 0.0:
                        x += alpha * diff
                    else:
                        x -= alpha * diff
                else:
                    x = (x + x_last)/2
            return x, is_converge
        
        def find_bx(x_center, R_aperture, alpha=1.0):
            x = x_center
            x_last = 0.0 # temp
            for k in range(100):
                o = torch.tensor([x, y, 0.0], dtype=torch.float)
                ray = Ray(o, d, wavelength, device=self.device)
                ray_final, valid = self.trace(ray, stop_ind=self.aperture_ind)[:2]
                x_aperture = ray_final.o[0].cpu().detach().numpy()
                diff = R_aperture - x_aperture
                if np.abs(diff) < 0.01:
                    print('`find_x` converges!')
                    break
                if valid:
                    x_last = x
                    if diff > 0.0:
                        x += alpha * diff
                    else:
                        x -= alpha * diff
                else:
                    x = (x + x_last)/2
            return x_last
        
        x_center, is_converge = find_x(alpha=-np.sign(view)*1.0)
        if not is_converge:
            x_center, is_converge = find_x(alpha=np.sign(view)*1.0)

        x_up = find_bx(x_center, R_aperture, alpha=1)
        x_down = find_bx(x_center, -R_aperture, alpha=-1)
        return x_up, x_down, x_center

    # ------------------------------------------------------------------------------------
    
    def render(self, ray, irr=1.0):
        """
        Forward rendering.
        """
        # TODO: remind users to prepare filmsize and pixelsize before using this function.
                    
        # trace rays
        ray_final, valid = self.trace(ray)

        # intersecting sensor plane
        t = (self.d_sensor - ray_final.o[...,2]) / ray_final.d[...,2]
        p = ray_final(t)

        R_sensor = [self.film_size[i] * self.pixel_size/2 for i in range(2)]
        valid = valid & (
            (-R_sensor[0] <= p[...,0]) & (p[...,0] <= R_sensor[0]) &
            (-R_sensor[1] <= p[...,1]) & (p[...,1] <= R_sensor[1])
        )

        # intensity
        J = irr
        p = p[valid]

        # compute shift and find nearest pixel index
        u = (p[...,0] + R_sensor[0]) / self.pixel_size
        v = (p[...,1] + R_sensor[1]) / self.pixel_size
        
        index_l = torch.stack(
            (torch.clamp(torch.floor(u).long(), min=0, max=self.film_size[0]-1),
            torch.clamp(torch.floor(v).long(), min=0, max=self.film_size[1]-1)),
            axis=-1
        )
        index_r = torch.stack(
            (torch.clamp(index_l[...,0] + 1, min=0, max=self.film_size[0]-1),
            torch.clamp(index_l[...,1] + 1, min=0, max=self.film_size[1]-1)),
            axis=-1
        )
        w_r = torch.clamp(torch.stack((u,v), axis=-1) - index_l, min=0, max=1)
        w_l = 1.0 - w_r
        del u, v

        # compute image
        I = torch.zeros(*self.film_size, device=self.device)
        I = torch.index_put(I, (index_l[...,0],index_l[...,1]), w_l[...,0]*w_l[...,1]*J, accumulate=True)
        I = torch.index_put(I, (index_r[...,0],index_l[...,1]), w_r[...,0]*w_l[...,1]*J, accumulate=True)
        I = torch.index_put(I, (index_l[...,0],index_r[...,1]), w_l[...,0]*w_r[...,1]*J, accumulate=True)
        I = torch.index_put(I, (index_r[...,0],index_r[...,1]), w_r[...,0]*w_r[...,1]*J, accumulate=True)
        return I

    def trace_valid(self, ray):
        """
        Trace rays to see if they intersect the sensor plane or not.
        """
        valid = self.trace(ray)[1]
        return valid

    def trace_to_sensor(self, ray, ignore_invalid=False):
        """
        Trace rays towards intersecting onto the sensor plane.
        """
        # trace rays
        ray_final, valid = self.trace(ray)
        ray_final = self.to_object.transform_ray(ray_final)   # Seems to work better that way
        
        # print("Rays final after last transform: ", ray_final.o[:5, :] if ray_final.o.ndim > 1 else None)
        # intersecting sensor plane
        t = (self.d_sensor - ray_final.o[...,2]) / ray_final.d[...,2]
        # print("d sensor :", self.d_sensor)
        # print("t values: ", t[:5] if t.ndim > 0 else t)
        p = ray_final(t)
        if ignore_invalid:
            p = p[valid]
        else:
            if len(p.shape) < 2:
                return p
            p = torch.reshape(p, (np.prod(p.shape[:-1]), 3))
        return p
        
    def trace_to_sensor_r(self, ray, ignore_invalid=False):
        """
        Trace rays towards intersecting onto the sensor plane, with records.
        """
        # trace rays
        #print("Rays before trace_r: ", ray.d)
        ray_final, valid, oss = self.trace_r(ray)
        #print("Rays final before to_object: ", ray.d)
        ray_final = self.to_object.transform_ray(ray_final)   # Seems to work better that way

        #print("Rays final after last transform: ", ray_final.d)
        # intersecting sensor plane
        t = (self.d_sensor - ray_final.o[...,2]) / ray_final.d[...,2]
        p = ray_final(t)
        valid_r = length2(p[..., :2]) - self.r_last**2
        valid = valid & (valid_r <= 0)
        if ignore_invalid:
            p = p[valid]
        else:
            p = torch.reshape(p, (np.prod(p.shape[:-1]), 3))
        
        for v, os, pp in zip(valid, oss, p):
            if v:
                os.append(pp.cpu().detach().numpy())

        return p, oss

    def trace(self, ray, stop_ind=None):
        # update transformation when doing pose estimation
        if not hasattr(self.origin, 'value'):
            if (
                self.origin.requires_grad
                or
                self.shift.requires_grad
                or
                self.theta_x.requires_grad
                or
                self.theta_y.requires_grad
                or
                self.theta_z.requires_grad
            ):
                self.update()
        # in local
        ray_in = self.to_object.transform_ray(ray)

        basic_dir = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float, device=self.device)
        transformed_dir = self.to_object.transform_vector(basic_dir)

        valid, ray_out = self._trace(ray_in, stop_ind=stop_ind, record=False, transformed_dir=transformed_dir)
        # in world
        ray_final = self.to_world.transform_ray(ray_out)

        return ray_final, valid

    def trace_r(self, ray, stop_ind=None):
        # update transformation when doing pose estimation
        if not hasattr(self.origin, 'value'):
            if (
                self.origin.requires_grad
                or
                self.shift.requires_grad
                or
                self.theta_x.requires_grad
                or
                self.theta_y.requires_grad
                or
                self.theta_z.requires_grad
            ):
                self.update()

        # in local
        #print("Before to object: ", (ray.d[..., 2] > 0).all())
        ray_in = self.to_object.transform_ray(ray)
        #print("After to object: ", (ray_in.d[..., 2] > 0).all())
        #print("Ray before object: ", ray)
        #print("Ray after object: ", ray_in)

        basic_dir = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float, device=self.device)
        transformed_dir = self.to_object.transform_vector(basic_dir)

        valid, ray_out, oss = self._trace(ray_in, stop_ind=stop_ind, record=True, transformed_dir=transformed_dir)
        
        # in world
        ray_final = self.to_world.transform_ray(ray_out)
        #print("Ray after trace: ", ray_out)
        #print("Ray after world: ", ray_final)
        #print("After to world: ", (ray_final.d[..., 2] > 0).all())
        
        for os in oss:
            for o in os:
                os = self.to_world.transform_point(torch.tensor(np.asarray(os), dtype=torch.float, device=self.device)).cpu().detach().numpy()

        return ray_final, valid, oss

    # ------------------------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------------------------
    def prepare_mts(self, pixel_size, film_size, R=np.eye(3), t=np.zeros(3)):
        # TODO: this is actually prepare_backward tracing ...
        """
        Revert surfaces for Mitsuba2 rendering.
        """
        if self.mts_prepared:
            print('MTS already prepared for this lensgroup.')
            return
            
        # sensor parameters
        self.pixel_size = pixel_size.value if hasattr(pixel_size, 'value') else pixel_size # [mm]
        self.film_size = film_size # [pixel]

        # rendering parameters
        self.mts_Rt = Transformation(R, t) # transformation of the lensgroup
        self.mts_Rt.to(self.device)

        # for visualization
        self.r_last = self.pixel_size * max(self.film_size) / 2

        # TODO: could be further optimized:
        # treat the lenspart as a camera; append one more surface to it
        self.surfaces.append(Aspheric(self.r_last, self.d_sensor, 0.0))

        # reverse surfaces
        d_total = self.surfaces[-1].d
        for i in range(len(self.surfaces)):
            self.surfaces[i].d = d_total - self.surfaces[i].d
            self.surfaces[i].reverse()
        self.surfaces.reverse()
        self.surfaces.pop(0) # remove sensor plane

        # reverse materials
        self.materials.reverse()

        # aperture plane (TODO: could be optimized further to trace pupil positions)
        self.aperture_radius = self.surfaces[0].r
        self.aperture_distance = self.surfaces[0].d
        self.mts_prepared = True
        self.d_sensor = 0

    def _generate_sensor_samples(self):
        sX, sY = np.meshgrid(
            np.linspace(0, 1, self.film_size[0]),
            np.linspace(0, 1, self.film_size[1])
        )
        return np.stack((sX.flatten(), sY.flatten()), axis=1)

    def _generate_aperture_samples(self):
        Dx = np.random.rand(*self.film_size)
        Dy = np.random.rand(*self.film_size)
        [px, py] = Sampler().concentric_sample_disk(Dx, Dy)
        return np.stack((px.flatten(), py.flatten()), axis=1)

    def sample_ray_sensor_pinhole(self, wavelength, focal_length):
        """
        Sample ray on the sensor plane, assuming a pinhole camera model, given a focal length.
        """
        if not self.mts_prepared:
            raise Exception('MTS unprepared; please call `prepare_mts()` first!')
        
        N = np.prod(self.film_size)

        # sensor and aperture plane samplings
        sample2 = self._generate_sensor_samples()
        
        # wavelength [nm]
        wavelength = torch.tensor(wavelength * np.ones(N), dtype=torch.float)

        # normalized to [-0,5, 0.5]
        sample2 = sample2 - 0.5

        # sample sensor and aperture planes
        p_sensor = sample2 * np.array([
            self.pixel_size * self.film_size[0], self.pixel_size * self.film_size[1]
        ])[None,:]
        
        # aperture samples (last surface plane)
        p_aperture = 0
        d_xy = p_aperture - p_sensor

        # construct ray
        o = torch.tensor(np.hstack((p_sensor, np.zeros((N,1)))).reshape((N,3)), dtype=torch.float)
        d = torch.tensor(np.hstack((d_xy, focal_length * np.ones((N,1)))).reshape((N,3)), dtype=torch.float)
        d = normalize(d)

        ray = Ray(o, d, wavelength, device=self.device)
        valid = torch.ones(ray.o[..., 2].shape, device=self.device).bool()
        return valid, ray
    
    def sample_ray_sensor(self, wavelength, offset=np.zeros(2), numerical_aperture = 0.05, mask_pos = None):
        """
        Sample rays on the sensor plane.
        """
        if not self.mts_prepared:
            raise Exception('MTS unprepared; please call `prepare_mts()` first!')
        
        N = np.prod(self.film_size)
        
        # sensor and aperture plane samplings
        sample2 = self._generate_sensor_samples()
        sample3 = self._generate_aperture_samples()

        # wavelength [nm]
        wav = (wavelength.item() if not isinstance(wavelength, float) else wavelength) * np.ones(N)
        
        # sample ray
        valid, ray = self._sample_ray_render(N, wav, sample2, sample3, offset, aperture_angle=numerical_aperture)

        # print("Sampled ray : ", ray)
        # print("Rendered ray: ", ray)
        ray_new = self.to_world.transform_ray(ray)

        return valid, ray_new
    
    def _sample_ray_render(self, N, wav, sample2, sample3, offset, aperture_angle=np.pi/4, mask_pos = None):
        """
        `offset`: sensor position offsets [mm].
        """

        # sample2 \in [ 0, 1]^2
        # sample3 \in [-1, 1]^2
        if not self.mts_prepared:
            raise Exception('MTS unprepared; please call `prepare_mts()` first!')
        
        # normalized to [-0,5, 0.5]
        sample2 = sample2 - 0.5
        
        # sample sensor and aperture planes
        self.pixel_size = self.pixel_size.value if hasattr(self.pixel_size, 'value') else self.pixel_size
        p_sensor = sample2 * np.array([
                self.pixel_size * self.film_size[0], self.pixel_size * self.film_size[1]
            ])[None,:]    

        # perturb sensor position by half pixel size
        p_sensor = p_sensor + (np.random.rand(*p_sensor.shape) - 0.5) * self.pixel_size

        #old_p_sensor_norm = np.linalg.norm(p_sensor, axis=1)

        # offset sensor positions
        p_sensor = p_sensor + offset

        self.aperture_radius = self.aperture_radius.value if hasattr(self.aperture_radius, 'value') else self.aperture_radius

        # aperture samples (last surface plane)
        p_aperture = sample3 * self.aperture_radius
        d_xy = p_aperture - p_sensor

        # self.aperture_distance = torch.abs(self.aperture_distance) if isinstance(self.aperture_distance, torch.tensor) else np.abs(self.aperture_distance)

        # construct ray
        d_sensor = self.d_sensor.item() if (isinstance(self.d_sensor, torch.Tensor) or isinstance(self.d_sensor, np.ndarray)) else (self.d_sensor if not hasattr(self.d_sensor, 'value') else self.d_sensor.value)

        aperture_distance = self.aperture_distance.item() if (isinstance(self.aperture_distance, torch.Tensor) or isinstance(self.aperture_distance, np.ndarray)) else (self.aperture_distance if not hasattr(self.aperture_distance, 'value') else self.aperture_distance.value)

        aperture_distance_big = aperture_distance * np.ones((N,1))

        
        o = torch.tensor(np.hstack((p_sensor, np.zeros((N,1)) + d_sensor)).reshape((N,3)).tolist(), dtype=torch.float)

        if mask_pos is not None:
            o[..., 2] += mask_pos

        d = np.hstack((d_xy, aperture_distance_big)).reshape((N,3))

        factor = aperture_distance*np.tan(aperture_angle)/(np.sqrt(d[:,0]**2 + d[:,1]**2).max())
        factor = factor if isinstance(factor, float) else factor.value

        # print("aperture_distance: ", aperture_distance)
        # print("aperture angle: ", aperture_angle)
        # print("d_xy: ", d_xy)
        # print("factor: ", factor)
        # print("d_xy * factor: ", d_xy*factor)

        d = torch.tensor(np.concatenate((d_xy*factor, aperture_distance_big), axis=1).reshape((N,3)), dtype=torch.float)
        d = normalize(d)
        wavelength = torch.tensor(wav).float()
        created_ray = Ray(o, d, wavelength, device=self.device)

        # print("Origin ray: ", o)
        # print("Origin direction: ", d)
        # trace        

        # print("Created ray: ", created_ray)
        # print("Shifted ray: ", shifted_ray)
        # print("t: ", self.to_object.t)
        # print("R: ", self.to_object.R)
        is_shifted = False
        # print("origin ray: ", created_ray.o)

        # Used because the acquisition is shifted afterwards, so that's why the *2 is here, and why it isn't "compensated" as it is in the x direction
        if torch.is_tensor(self.shift[1]) and torch.is_tensor(self.origin[1]):
            created_ray.o[...,1] -= 2*(self.shift[1].item() + self.origin[1].item()) # To shift the sensor plane to its true place: y axis only because it is flipped along that axis (x causes problems in this case, y fixes problems)
        else:
            created_ray.o.value.at[...,1].add(-2*(self.shift[1].value + self.origin[1].value))



        if is_shifted:
            raise ValueError("Shifted ray in sampling is deprecated. Use created ray")
            shifted_ray = 0.
            valid, ray = self._trace(shifted_ray)
        else:
            basic_dir = torch.tensor([0., 0., 1.], dtype=torch.float).to(self.device)
            transformed_dir = self.to_object.transform_vector(basic_dir)
            #print("t: ", self.to_object.t)
            #print("R: ", self.to_object.R)

            valid, ray = self._trace(created_ray, transformed_dir=transformed_dir)
        
        return valid, ray

    # ------------------------------------------------------------------------------------
    
    def _refract(self, wi, n, eta, approx=False):
        """
        Snell's law (surface normal n defined along the positive z axis)
        https://physics.stackexchange.com/a/436252/104805
        """
        if type(eta) is float:
            eta_ = eta
        else:
            if np.prod(eta.shape) > 1:
                eta_ = eta[..., None]
            else:
                eta_ = eta
                
        cosi = torch.sum(wi * n, axis=-1)

        if approx:
            tmp = 1. - eta**2 * (1. - cosi)
            valid = tmp > 0.
            wt = tmp[..., None] * n + eta_ * (wi - cosi[..., None] * n)
        else:
            cost2 = 1. - (1. - cosi**2) * eta**2
            
            # 1. get valid map; 2. zero out invalid points; 3. add eps to avoid NaN grad at cost2==0.
            valid = cost2 > 0.
            cost2 = torch.clamp(cost2, min=1e-8)
            tmp = torch.sqrt(cost2)

            # here we do not have to do normalization because if both wi and n are normalized,
            # then output is also normalized.
            wt = tmp[..., None] * n + eta_ * (wi - cosi[..., None] * n)
        return valid, wt

    def _trace(self, ray, stop_ind=None, record=False, transformed_dir = torch.tensor([0., 0., 1.], dtype=torch.float)):
        if stop_ind is None:
            stop_ind = len(self.surfaces)-1  # last index to stop
        is_forward = (ray.d[..., 2]*transformed_dir[-1] > 0).all()
        #is_forward = is_forward.value if hasattr(is_forward, 'value') else is_forward
        is_forward = True if hasattr(is_forward, 'value') else is_forward #TODO change because it is not necessarily true but having troubles with torch2jax with this...

        #print("is_forward: ", is_forward)

        if hasattr(is_forward, 'value'):
            return is_forward.cond(lambda: self._forward_tracing(ray, stop_ind, record, transformed_dir=transformed_dir),
                                   lambda: self._backward_tracing(ray, stop_ind, record, transformed_dir=transformed_dir))
        else:
            #print(is_forward, transformed_dir)
            # TODO: Check ray origins to ensure valid ray intersections onto the surfaces
            if is_forward:
                return self._forward_tracing(ray, stop_ind, record, transformed_dir=transformed_dir)
            else:
                return self._backward_tracing(ray, stop_ind, record, transformed_dir=transformed_dir)

    def _forward_tracing(self, ray, stop_ind, record, transformed_dir = torch.tensor([0., 0., 1.], dtype=torch.float)):
        wavelength = ray.wavelength
        dim = ray.o[..., 2].shape
        if record:
            oss = []
            for i in range(dim[0]):
                oss.append([ray.o[i,:].cpu().detach().numpy()])

        valid = torch.ones(dim, device=self.device, dtype=torch.bool)

        for i in range(stop_ind+1):
            #print(i, self.surfaces[i])

            if record and isinstance(self.surfaces[i], Blackbox):
                pos_entry = self.surfaces[i].entry_plane_position(ray)
                for j in range(dim[0]):
                    for os, v, pp in zip(oss, valid.cpu().detach().numpy(), pos_entry.cpu().detach().numpy()):
                        # print("pos_entry: : ", pp)
                        os.append(pp)

            eta = self.materials[i].ior(wavelength) / self.materials[i+1].ior(wavelength)

            # ray intersecting surface
            valid_o, p = self.surfaces[i].ray_surface_intersection(ray, valid)

            # get surface normal and refract 
            n = self.surfaces[i].normal(p[..., 0], p[..., 1])*torch.sign(transformed_dir[-1]) # adjust the normal direction
            ray.o = p
            try:
                valid_d, d = self.surfaces[i].refract(ray)
            except AttributeError:
                valid_d, d = self._refract(ray.d, -n, eta) # forward: revert the normal
            
            # check validity
            # print("Valid: ", valid, "Valid_o: ", valid_o, "Valid_d: ", valid_d)
            # if hasattr(valid, 'shape') and hasattr(valid_o, 'shape') and hasattr(valid_d, 'shape'):
            #     print("Valid: ", valid.shape, "Valid_o: ", valid_o.shape, "Valid_d: ", valid_d.shape)
            valid = valid & valid_o & valid_d
            
            if not valid.any():
                break

            # update ray {o,d}
            if record: # TODO: make it pythonic ...
                for os, v, pp in zip(oss, valid.cpu().detach().numpy(), p.cpu().detach().numpy()):
                    # if v:
                    os.append(pp)
            ray.o = p
            ray.d = d
        
        if record:
            return valid, ray, oss
        else:
            return valid, ray
        
    def _backward_tracing(self, ray, stop_ind, record, transformed_dir = torch.tensor([0., 0., 1.], dtype=torch.float)):
        wavelength = ray.wavelength
        dim = ray.o[..., 2].shape
        
        if record:
            oss = []
            for i in range(dim[0]):
                oss.append([ray.o[i,:].cpu().detach().numpy()])

        valid = torch.ones(dim, device=ray.o.device).bool()
        for i in np.flip(range(stop_ind+1)):
            surface = self.surfaces[i]
            eta = self.materials[i+1].ior(wavelength) / self.materials[i].ior(wavelength)

            # ray intersecting surface
            valid_o, p = surface.ray_surface_intersection(ray, valid)

            # get surface normal and refract 
            n = surface.normal(p[..., 0], p[..., 1]) * torch.sign(transformed_dir[-1]) # adjust the normal direction
            try:
                valid_d, d = self.surfaces[i].refract(ray)
            except AttributeError:
                valid_d, d = self._refract(ray.d, n, eta) # backward: no need to revert the normal

            # check validity
            valid = valid & valid_o & valid_d
            if not valid.any():
                break

            # update ray {o,d}
            if record: # TODO: make it pythonic ...
                for os, v, pp in zip(oss, valid.cpu().detach().numpy(), p.cpu().detach().numpy()):
                    if v:
                        os.append(pp)
            ray.o = p
            ray.d = d

        if record:
            return valid, ray, oss
        else:
            return valid, ray

    def _generate_points(self, surface, with_boundary=False):
        R = surface.r
        x = y = torch.linspace(-R, R, surface.APERTURE_SAMPLING, device=self.device)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        Z = surface.surface_with_offset(X, Y)
        valid = surface.is_valid(torch.stack((x,y), axis=-1))

        if with_boundary:
            from scipy import ndimage
            tmp = ndimage.convolve(valid.cpu().numpy().astype('float'), np.array([[0,1,0],[1,0,1],[0,1,0]]))
            boundary = valid.cpu().numpy() & (tmp != 4)
            boundary = boundary[valid.cpu().numpy()].flatten()
        points_local = torch.stack(tuple(v[valid].flatten() for v in [X, Y, Z]), axis=-1)
        points_world = self.to_world.transform_point(points_local).T.cpu().detach().numpy()
        if with_boundary:
            return points_world, boundary
        else:
            return points_world


class Surface(PrettyPrinter):
    """
    This is the base class for optical surfaces.

    The surface is parameterized as an implicit function f(x,y,z) = 0.
    For simplicity, we assume the surface function f(x,y,z) can be decomposed as:
    
    f(x,y,z) = g(x,y) + h(z),

    where g(x,y) and h(z) are explicit functions to be defined in sub-classes.

    Args:
        r: Radius of the aperture (default to be circular, unless specified as square).
        d: Distance of z-direction in global coordinate
        is_square: is the aperture square
        device: Torch device
    """
    def __init__(self, r, d, is_square=False, device=torch.device('cpu')):
        if torch.is_tensor(d):
            self.d = d
        else:
            self.d = torch.tensor(np.asarray(float(d)), dtype=torch.float, device=device) if not hasattr(d, 'value') else d
        self.is_square = is_square
        self.r = float(r) if not hasattr(r, 'value') else r
        self.device = device

        # There are the parameters controlling the accuracy of ray tracing.
        self.NEWTONS_MAXITER = 10
        self.NEWTONS_TOLERANCE_TIGHT = 50e-6 # in [mm], i.e. 50 [nm] here (up to <10 [nm])
        self.NEWTONS_TOLERANCE_LOOSE = 300e-6 # in [mm], i.e. 300 [nm] here (up to <10 [nm])
        self.APERTURE_SAMPLING = 257
    
    # === Common methods (must not be overridden)
    def surface_with_offset(self, x, y):
        """
        Returns the z coordinate plus the surface's own distance; useful when drawing the surfaces.
        """
        return self.surface(x, y) + self.d
    
    def normal(self, x, y):
        """
        Returns the 3D normal vector of the surface at 2D coordinate (x,y), in local coordinate.
        """
        ds_dxyz = self.surface_derivatives(x, y)
        return normalize(torch.stack(ds_dxyz, dim=-1))

    def surface_area(self):
        """
        Computes the surface's area.
        """
        if self.is_square:
            return self.r**2
        else: # is round
            return np.pi * self.r**2
    
    def mesh(self):
        """
        Generates a 2D meshgrid for the current surface.
        """
        x, y = torch.meshgrid(
            torch.linspace(-self.r, self.r, self.APERTURE_SAMPLING, device=self.device),
            torch.linspace(-self.r, self.r, self.APERTURE_SAMPLING, device=self.device),
            indexing='ij'
        )
        valid_map = self.is_valid(torch.stack((x,y), axis=-1))
        return self.surface(x, y) * valid_map

    def sdf_approx(self, p):
        """
        (Approximated) Signed Distance Function (SDF) of a 2D point p to the surface's aperture boundary.
        If:
        - Returns < 0: p is within the surface's aperture.
        - Returns = 0: p is at the surface's aperture boundary.
        - Returns > 0: p is outside of the surface's aperture.

        Args:
            p: Local 2D point.
        
        Returns:
            A SDF mask.
        """
        if self.is_square:
            return torch.max(torch.abs(p) - self.r, axis=-1)[0]
        else: # is round
            return length2(p) - self.r**2
    
    def is_valid(self, p):
        """
        If a 2D point p is valid, i.e. if p is within the surface's aperture.
        """
        return (self.sdf_approx(p) < 0.0).bool()

    def ray_surface_intersection(self, ray, active=None):
        """
        Computes ray-surface intersection, one of the most crucial functions in this class.
        Given ray(s) and an activity mask, the function computes the intersection point(s),
        and determines if the intersection is valid, and update the active mask accordingly. 
        
        Args:
            ray: Rays.
            active: The initial active mask.

        Returns:
            valid_o: The updated active mask (if the current ray is physically active in tracing).
            local: The computed intersection point(s).
        """
        solution_found, local = self.newtons_method(ray.maxt, ray.o, ray.d)
        
        valid_o = solution_found & self.is_valid(local[...,0:2])
        if active is not None:
            valid_o = active & valid_o

        if hasattr(self, 'mask'):
            if not torch.is_tensor(self.mask):
                self.mask = torch.from_numpy(self.mask)
            self.mask = self.mask.to(self.device)

            shape_r, shape_c = self.mask.shape
            x_in_coor = (local[...,0] + self.r)/(2*self.r)*shape_r
            y_in_coor = (local[...,1] + self.r)/(2*self.r)*shape_c

            x_in_coor = torch.clip(x_in_coor, 0, shape_c-1).int()
            y_in_coor = torch.clip(y_in_coor, 0, shape_r-1).int()
            valid_o = valid_o & (self.mask[x_in_coor, y_in_coor] != 0.)

        return valid_o, local

    def newtons_method(self, maxt, o, D, option='implicit'):
        """
        Newton's method to find the root of the ray-surface intersection point.
        
        Two modes are supported here:

        1. 'explicit": This implements the loop using autodiff, and gradients will be
        accurate for o, D, and self.parameters. Slow and memory-consuming.
        
        2. 'implicit": This implements the loop using implicit-layer theory, find the 
        solution without autodiff, then hook up the gradient. Less memory-consuming.

        Args:
            maxt: The maximum travel distance of a single ray.
            o: The origins of the rays.
            D: The directional vector of the rays.
            option: The computing modes.

        Returns:
            valid: The updated active mask (if the current ray is physically active in tracing).
            p: The computed intersection point(s).
        """
        
        # pre-compute constants
        ox, oy, oz = (o[..., i].clone() for i in range(3))
        dx, dy, dz = (D[..., i].clone() for i in range(3))
        A = dx**2 + dy**2
        B = 2 * (dx * ox + dy * oy)
        C = ox**2 + oy**2

        # initial guess of t
        t0 = (self.d - oz) / dz
        
        if option == 'explicit':
            t, t_delta, valid = self.newtons_method_impl(
                maxt, t0, dx, dy, dz, ox, oy, oz, A, B, C
            )
        elif option == 'implicit':
            with torch.no_grad():
                t, t_delta, valid = self.newtons_method_impl(
                    maxt, t0, dx, dy, dz, ox, oy, oz, A, B, C
                )
                s_derivatives_dot_D = self.surface_and_derivatives_dot_D(
                    t, dx, dy, dz, ox, oy, t_delta * dz, A, B, C
                )[1]
            t = t0 + t_delta
            t = t - (self.g(ox + t * dx, oy + t * dy) + self.h(oz + t * dz) + self.d)/s_derivatives_dot_D
        else:
            raise Exception('option={} is not available!'.format(option))

        p = o + t[..., None] * D

        return valid, p

    def newtons_method_impl(self, maxt, t0, dx, dy, dz, ox, oy, oz, A, B, C):
        """
        The actual implementation of Newton's method.

        Args:
            dx,dy,dx,ox,oy,oz,A,B,C: Variables to a quadratic problem.
        
        Returns:
            t: The travel distance of the ray.
            t_delta: The incremental change of t at each iteration.
            valid: The updated active mask (if the current ray is physically active in tracing).
        """
        if oz.numel() < 2:
            # if oz.numel() == 0:
            #     return torch.zeros_like(oz), torch.zeros_like(oz), torch.zeros_like(oz).bool()
            oz = torch.tensor([oz.item()], dtype=torch.float).to(self.device)
        t_delta = torch.zeros_like(oz)

        # iterate until the intersection error is small
        t        = maxt * torch.ones_like(oz)
        residual = maxt * torch.ones_like(oz)
        it = 0
        while (torch.abs(residual) > self.NEWTONS_TOLERANCE_TIGHT).any() and (it < self.NEWTONS_MAXITER):
            it += 1
            t = t0 + t_delta
            residual, s_derivatives_dot_D = self.surface_and_derivatives_dot_D(
                t, dx, dy, dz, ox, oy, t_delta * dz, A, B, C # here z = t_delta * dz
            )
            t_delta = t_delta - residual / s_derivatives_dot_D
        t = t0 + t_delta
        valid = (torch.abs(residual) < self.NEWTONS_TOLERANCE_LOOSE) & (t <= maxt)
        return t, t_delta, valid

    # === Virtual methods (must be overridden)
    def g(self, x, y):
        """
        Function g(x,y).

        Args:
            x: The x local coordinate.
            y: The y local coordinate.

        Returns:
            g(x,y): Function g(x,y) at (x,y).
        """
        raise NotImplementedError()

    def dgd(self, x, y):
        """
        Derivatives of g: (dg/dx, dg/dy).

        Args:
            x: The x local coordinate.
            y: The y local coordinate.

        Returns:
            dg/dx: dg/dx of function g(x,y) at (x,y).
            dg/dy: dg/dy of function g(x,y) at (x,y).
        """
        raise NotImplementedError()

    def h(self, z):
        """
        Function h(z).

        Args:
            z: The z local coordinate.

            
        Returns:
            h(z): Function h(z) at z.
        """
        raise NotImplementedError()

    def dhd(self, z):
        """
        Derivatives of h: dh/dz.

        Args:
            z: The z local coordinate.

        Returns:
            dh/dz: dh/dz of function h(z) at z.
        """
        raise NotImplementedError()

    def surface(self, x, y):
        """
        Solve z from h(z) = -g(x,y).
        
        Args:
            x: The x local coordinate.
            y: The y local coordinate.

        Returns:
            z: Surface's z coordinate.
        """
        raise NotImplementedError()

    def reverse(self):
        raise NotImplementedError()

    # === Default methods (better be overridden)
    def surface_derivatives(self, x, y):
        """
        Computes the surface's spatial derivatives:
        
        Assume the surface height function f(x,y,z) = g(x,y) + h(z). The spatial derivatives are:
        
        \nabla f = \nabla (g(x,y) + h(z)) = (dg/dx, dg/dy, dh/dz).
        
        (Note: this default implementation is not efficient)
        
        Args:
            x: The x local coordinate.
            y: The y local coordinate.

        Returns:
            gx: dg/dx.
            gy: dg/dy.
            hz: dh/dz.
        """
        gx, gy = self.dgd(x, y)
        z = self.surface(x, y)
        return gx, gy, self.dhd(z)
        
    def surface_and_derivatives_dot_D(self, t, dx, dy, dz, ox, oy, z, A, B, C):
        """
        Computes the surface and the dot product of its spatial derivatives and ray direction.

        Assume the surface height function f(x,y,z) = g(x,y) + h(z). The outputs are:
        
        g(x,y) + h(z)  and  (dg/dx, dg/dy, dh/dz) \cdot (dx,dy,dz).

        (Note: this default implementation is not efficient)

        Args:
            t: The travel distance of the considered ray(s).
            dx,dy,dx,ox,oy,oz,A,B,C: Variables to a quadratic problem.

        Returns:
            s: Value of f(x,y,z). The intersection is at the surface if s equals zero.
            sx*dx + sy*dy + sz*dz: The dot product between the surface's spatial derivatives and ray direction d.
        """
        x = ox + t * dx
        y = oy + t * dy
        s = self.g(x,y) + self.h(z)
        sx, sy = self.dgd(x, y)
        sz = self.dhd(z)
        return s, sx*dx + sy*dy + sz*dz


class Aspheric(Surface):
    """
    This is the aspheric surface class, implementation follows: https://en.wikipedia.org/wiki/Aspheric_lens.

    The surface is parameterized as an implicit function f(x,y,z) = 0.
    For simplicity, we assume the surface function f(x,y,z) can be decomposed as:
    
    f(x,y,z) = g(x,y) + h(z),

    where g(x,y) and h(z) are explicit functions:
    
    g(x,y) = c * r**2 / (1 + sqrt( 1 - (1+k) * r**2/R**2 )) + ai[0] * r**4 + ai[1] * r**6 + \cdots.
    h(z) = -z.
    
    Args (new attributes):
        c: Surface curvature, or one over radius of curvature.
        k: Conic coefficient.
        ai: Aspheric parameters, could be a vector. When None, the surface is spherical.
    """
    def __init__(self, r, d, c=0., k=0., ai=None, is_square=False, device=torch.device('cpu')):
        Surface.__init__(self, r, d, is_square, device)
        self.c, self.k = (torch.tensor(np.array(v), dtype=torch.float) for v in [c, k])
        self.ai = None
        if ai is not None:
            self.ai = torch.tensor(np.array(ai), dtype=torch.float)

    # === Common methods
    def g(self, x, y):
        return self._g(x**2 + y**2)

    def dgd(self, x, y):
        dsdr2 = 2 * self._dgd(x**2 + y**2)
        return dsdr2*x, dsdr2*y

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)

    def surface(self, x, y):
        return self._g(x**2 + y**2)

    def reverse(self):
        self.c = -self.c
        if self.ai is not None:
            self.ai = -self.ai

    def surface_derivatives(self, x, y):
        dsdr2 = 2 * self._dgd(x**2 + y**2)
        return dsdr2*x, dsdr2*y, -torch.ones_like(x)

    def surface_and_derivatives_dot_D(self, t, dx, dy, dz, ox, oy, z, A, B, C):
        #pylint: disable=unused-argument
        # TODO: could be further optimized
        r2 = A * t**2 + B * t + C
        return self._g(r2) - z, self._dgd(r2) * (2*A*t + B) - dz
    
    # === Private methods
    def _g(self, r2):
        tmp = r2*self.c
        total_surface = tmp / (1 + torch.sqrt(1 - (1+self.k) * tmp*self.c))
        higher_surface = 0
        if self.ai is not None:
            for i in np.flip(range(len(self.ai))):
                higher_surface = r2 * higher_surface + self.ai[i]
            higher_surface = higher_surface * r2**2
        return total_surface + higher_surface
    
    def _dgd(self, r2):
        alpha_r2 = (1 + self.k) * self.c**2 * r2
        tmp = torch.sqrt(1 - alpha_r2) # TODO: potential NaN grad
        total_derivative = self.c * (1 + tmp - 0.5*alpha_r2) / (tmp * (1 + tmp)**2)

        higher_derivative = 0
        if self.ai is not None:
            for i in np.flip(range(len(self.ai))):
                higher_derivative = r2 * higher_derivative + (i+2) * self.ai[i]
        return total_derivative + higher_derivative * r2


# ----------------------------------------------------------------------------------------

class BSpline(Surface):
    """
    This is the B-Spline surface class, implementation follows Wikipedia, for freeform surfaces.

    The surface is parameterized as an implicit function f(x,y,z) = 0.
    For simplicity, we assume the surface function f(x,y,z) can be decomposed as:
    
    f(x,y,z) = g(x,y) + h(z),

    where g(x,y) and h(z) are explicit functions:
    
    g(x,y) is parameterized by a B-Spline surface.
    h(z) = -z.
    
    Args (new attributes):
        px: Polynomial order in x direction.
        py: Polynomial order in y direction.
        tx: Knots in x.
        ty: Knots in y.
        c: Spline coefficients.
    """
    def __init__(self, r, d, size, px=3, py=3, tx=None, ty=None, c=None, is_square=False, device=torch.device('cpu')): # input c is 1D
        Surface.__init__(self, r, d, is_square, device)
        self.px = px
        self.py = py
        self.size = np.asarray(size)

        # knots
        if tx is None:
            self.tx = None
        else:
            if len(tx) != size[0] + 2*(self.px + 1):
                raise Exception('len(tx) is not correct!')
            self.tx = torch.tensor(np.asarray(tx), dtype=torch.float).to(self.device)
        if ty is None:
            self.ty = None
        else:
            if len(ty) != size[1] + 2*(self.py + 1):
                raise Exception('len(ty) is not correct!')
            self.ty = torch.tensor(np.asarray(ty), dtype=torch.float).to(self.device)

        # c is the only differentiable parameter
        c_shape = size + np.array([self.px, self.py]) + 1
        if c is None:
            self.c = None
        else:
            c = np.asarray(c)
            if c.size != np.prod(c_shape):
                raise Exception('len(c) is not correct!')
            self.c = torch.tensor(c.reshape(*c_shape), dtype=torch.float).to(self.device)
        
        if (self.tx is None) or (self.ty is None) or (self.c is None):
            self.tx = self._generate_knots(self.r, size[0], p=px, device=device)
            self.ty = self._generate_knots(self.r, size[1], p=py, device=device)
            self.c = torch.zeros(*c_shape, device=device)
        else:
            self.to(self.device)

    @staticmethod
    def _generate_knots(R, n, p=3, device=torch.device('cpu')):
        t = np.linspace(-R, R, n)
        step = t[1] - t[0]
        T = t[0] - 0.9 * step
        np.pad(t, p+1, 'constant', constant_values=step)
        t = np.concatenate((np.ones(p+1)*T, t, -np.ones(p+1)*T), axis=0)
        return torch.tensor(t, dtype=torch.float).to(device)

    def fit(self, x, y, z, eps=1e-3):
        x, y, z = (v.flatten() for v in [x, y, z])

        # knot positions within [-r, r]^2
        X = np.linspace(-self.r, self.r, self.size[0])
        Y = np.linspace(-self.r, self.r, self.size[1])
        bs = LSQBivariateSpline(x, y, z, X, Y, kx=self.px, ky=self.py, eps=eps)
        # print('RMS residual error is {} um'.format(np.sqrt(bs.fp/len(z))*1e3))
        tx, ty = bs.get_knots()
        c = bs.get_coeffs().reshape(len(tx)-self.px-1, len(ty)-self.py-1)

        # convert to torch.tensor
        self.tx, self.ty, self.c = (torch.tensor(v, dtype=torch.float).to(self.device) for v in [tx, ty, c])

    # === Common methods
    def g(self, x, y):
        return self._deBoor2(x, y)

    def dgd(self, x, y):
        return self._deBoor2(x, y, dx=1), self._deBoor2(x, y, dy=1)

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)

    def surface(self, x, y):
        return self._deBoor2(x, y)

    def surface_derivatives(self, x, y):
        return self._deBoor2(x, y, dx=1), self._deBoor2(x, y, dy=1), -torch.ones_like(x)

    def surface_and_derivatives_dot_D(self, t, dx, dy, dz, ox, oy, z, A, B, C):
        #pylint: disable=unused-argument
        x = ox + t * dx
        y = oy + t * dy
        s, sx, sy = self._deBoor2(x, y, dx=-1, dy=-1)
        return s - z, sx*dx + sy*dy - dz

    def reverse(self):
        self.c = -self.c

    # === Private methods
    def _deBoor(self, x, t, c, p=3, is2Dfinal=False, dx=0):
        """
        Arguments
        ---------
        x: Position.
        t: Array of knot positions, needs to be padded as described above.
        c: Array of control points.
        p: Degree of B-spline.
        dx:
        - 0: surface only
        - 1: surface 1st derivative only
        - -1: surface and its 1st derivative
        """
        k = torch.sum((x[None,...] > t[...,None]).int(), axis=0) - (p+1)
        
        if is2Dfinal:
            inds = np.indices(k.shape)[0]
            def _c(jk): return c[jk, inds]
        else:
            def _c(jk): return c[jk, ...]

        need_newdim = (len(c.shape) > 1) & (not is2Dfinal)

        def f(a, b, alpha):
            if need_newdim:
                alpha = alpha[...,None]
            return (1.0 - alpha) * a + alpha * b
        
        # surface only
        if dx == 0:
            d = [_c(j+k) for j in range(0, p+1)]

            for r in range(-p, 0):
                for j in range(p, p+r, -1):
                    left = j+k
                    t_left  = t[left]
                    t_right = t[left-r]
                    alpha = (x - t_left) / (t_right - t_left)
                    d[j] = f(d[j-1], d[j], alpha)
            return d[p]

        # surface 1st derivative only
        if dx == 1:
            q = []
            for j in range(1, p+1):
                jk = j+k
                tmp = t[jk+p] - t[jk]
                if need_newdim:
                    tmp = tmp[..., None]
                q.append(p * (_c(jk) - _c(jk-1)) / tmp)

            for r in range(-p, -1):
                for j in range(p-1, p+r, -1):
                    left = j+k
                    t_right = t[left-r]
                    t_left_ = t[left+1]
                    alpha = (x - t_left_) / (t_right - t_left_)
                    q[j] = f(q[j-1], q[j], alpha)
            return q[p-1]
            
        # surface and its derivative (all)
        if dx < 0:
            d, q = [], []
            for j in range(0, p+1):
                jk = j+k
                c_jk = _c(jk)
                d.append(c_jk)
                if j > 0:
                    tmp = t[jk+p] - t[jk]
                    if need_newdim:
                        tmp = tmp[..., None]
                    q.append(p * (c_jk - _c(jk-1)) / tmp)

            for r in range(-p, 0):
                for j in range(p, p+r, -1):
                    left = j+k
                    t_left  = t[left]
                    t_right = t[left-r]
                    alpha = (x - t_left) / (t_right - t_left)
                    d[j] = f(d[j-1], d[j], alpha)

                    if (r < -1) & (j < p):
                        t_left_ = t[left+1]
                        alpha = (x - t_left_) / (t_right - t_left_)
                        q[j] = f(q[j-1], q[j], alpha)
            return d[p], q[p-1]

    def _deBoor2(self, x, y, dx=0, dy=0):
        """
        Arguments
        ---------
        x,  y : Position.
        dx, dy: 
        """
        if not torch.is_tensor(x):
            x = torch.tensor(np.asarray(x), dtype=torch.float).to(self.device)
        if not torch.is_tensor(y):
            y = torch.tensor(np.asarray(y), dtype=torch.float).to(self.device)
        dim = x.shape

        x = x.flatten()
        y = y.flatten()

        # handle boundary issue
        x = torch.clamp(x, min=-self.r, max=self.r)
        y = torch.clamp(y, min=-self.r, max=self.r)

        if (dx == 0) & (dy == 0):     # spline
            s_tmp = self._deBoor(x, self.tx, self.c, self.px)
            s = self._deBoor(y, self.ty, s_tmp.T, self.py, True)
            return s.reshape(dim)
        elif (dx == 1) & (dy == 0):  # x-derivative
            s_tmp = self._deBoor(y, self.ty, self.c.T, self.py)
            s_x = self._deBoor(x, self.tx, s_tmp.T, self.px, True, dx)
            return s_x.reshape(dim)
        elif (dy == 1) & (dx == 0):  # y-derivative
            s_tmp = self._deBoor(x, self.tx, self.c, self.px)
            s_y = self._deBoor(y, self.ty, s_tmp.T, self.py, True, dy)
            return s_y.reshape(dim)
        else:                       # return all
            s_tmpx = self._deBoor(x, self.tx, self.c, self.px)
            s_tmpy = self._deBoor(y, self.ty, self.c.T, self.py)
            s, s_x = self._deBoor(x, self.tx, s_tmpy.T, self.px, True, -abs(dx))
            s_y = self._deBoor(y, self.ty, s_tmpx.T, self.py, True, abs(dy))
            return s.reshape(dim), s_x.reshape(dim), s_y.reshape(dim)


class XYPolynomial(Surface):
    """
    This is the XY polynomial surface class, for freeform surfaces.
    
    The surface is parameterized as an implicit function f(x,y,z) = 0.
    For simplicity, we assume the surface function f(x,y,z) can be decomposed as:
    
    f(x,y,z) = g(x,y) + h(z),

    where g(x,y) and h(z) are explicit functions:
    
    g(x,y) = \sum{i,j} a_ij x^i y^{j-i}.
    h(z) = b z^2 - z.

    Or, re-write f(x,y,z) in the following:

    explicit:   b z^2 - z + \sum{i,j} a_ij x^i y^{j-i} = 0
    implicit:   (denote c = \sum{i,j} a_ij x^i y^{j-i})
                z = (1 - \sqrt{1 - 4 b c}) / (2b)
                
    explicit derivatives:
    (2 b z - 1) dz + \sum{i,j} a_ij x^{i-1} y^{j-i-1} ( i y dx + (j-i) x dy ) = 0

    dx = \sum{i,j} a_ij   i   x^{i-1} y^{j-i}
    dy = \sum{i,j} a_ij (j-i) x^{i}   y^{j-i-1}
    dz = 2 b z - 1
    
    Args (new attributes):
        J: Polynomial order.
        ai: Polynomial coefficients.
        b: Coefficient in h(z).
    """
    def __init__(self, r, d, J=0, ai=None, b=None, is_square=False, device=torch.device('cpu')):
        Surface.__init__(self, r, d, is_square, device)
        self.J  = J
        # differentiable parameters (default: all ai's and b are zeros)
        if ai is None:
            self.ai = torch.zeros(self.J2aisize(J)) if J > 0 else torch.array([0])
        else:
            if len(ai) != self.J2aisize(J):
                raise Exception("len(ai) != (J+1)*(J+2)/2 !")
            self.ai = torch.tensor(ai, dtype=torch.float).to(device)
        if b is None:
            b = 0.
        self.b = torch.tensor(np.asarray(b), dtype=torch.float).to(device)
        #print('ai.size = {}'.format(self.ai.shape[0]))
        self.to(self.device)
    
    @staticmethod
    def J2aisize(J):
        return int((J+1)*(J+2)/2)

    def center(self):
        x0 = -self.ai[2]/self.ai[5]
        y0 = -self.ai[1]/self.ai[3]
        return x0, y0

    def fit(self, x, y, z):
        x, y, z = (torch.tensor(v.flatten(), dtype=torch.float) for v in [x, y, z])
        A, AT = self._construct_A(x, y, z**2)
        coeffs = torch.solve(AT @ z[...,None], AT @ A)[0]
        self.b  = coeffs[0][0]
        self.ai = coeffs[1:].flatten()

    # === Common methods
    def g(self, x, y):
        if type(x) is torch.tensor:
            c = torch.zeros_like(x)
        elif type(x) is np.ndarray:
            c = np.zeros_like(x)
        else:
            c = 0.0
        count = 0
        for j in range(self.J+1):
            for i in range(j+1):
                # c = c + self.ai[count] * torch.pow(x, i) * torch.pow(y, j-i)
                c = c + self.ai[count] * x**i * y**(j-i)
                count += 1
        return c

    def dgd(self, x, y):
        if type(x) is torch.tensor:
            sx = torch.zeros_like(x)
            sy = torch.zeros_like(x)
        elif type(x) is np.ndarray:
            sx = np.zeros_like(x)
            sy = np.zeros_like(x)
        else:
            sx = 0.0
            sy = 0.0
        count = 0
        for j in range(self.J+1):
            for i in range(j+1):
                if j > 0:
                    sx = sx + self.ai[count] * i * x**max(i-1,0) * y**(j-i)
                    sy = sy + self.ai[count] * (j-i) * x**i * y**max(j-i-1,0)
                count += 1
        return sx, sy

    def h(self, z):
        return self.b * z**2 - z

    def dhd(self, z):
        return 2 * self.b * z - torch.ones_like(z)

    def surface(self, x, y):
        c = self.g(x, y)
        return self._solve_for_z(c)

    def reverse(self):
        self.b = -self.b
        self.ai = -self.ai

    def surface_derivatives(self, x, y):
        x, y = (v if torch.is_tensor(x) else torch.tensor(v, dtype=torch.float) for v in [x, y])
        sx = torch.zeros_like(x)
        sy = torch.zeros_like(x)
        c = torch.zeros_like(x)
        count = 0
        for j in range(self.J+1):
            for i in range(j+1):
                c = c + self.ai[count] * torch.pow(x, i) * torch.pow(y, j-i)
                if j > 0:
                    sx = sx + self.ai[count] * i * torch.pow(x, max(i-1,0)) * torch.pow(y, j-i)
                    sy = sy + self.ai[count] * (j-i) * torch.pow(x, i) * torch.pow(y, max(j-i-1,0))
                count += 1
        z = self._solve_for_z(c)
        return sx, sy, self.dhd(z)
        
    def surface_and_derivatives_dot_D(self, t, dx, dy, dz, ox, oy, z, A, B, C):
        #pylint: disable=unused-argument
        # (basically a copy of `surface_derivatives`)
        x = ox + t * dx
        y = oy + t * dy
        sx = torch.zeros_like(x)
        sy = torch.zeros_like(x)
        c = torch.zeros_like(x)
        count = 0
        for j in range(self.J+1):
            for i in range(j+1):
                c = c + self.ai[count] * torch.pow(x, i) * torch.pow(y, j-i)
                if j > 0:
                    sx = sx + self.ai[count] * i * torch.pow(x, max(i-1,0)) * torch.pow(y, j-i)
                    sy = sy + self.ai[count] * (j-i) * torch.pow(x, i) * torch.pow(y, max(j-i-1,0))
                count += 1
        s = c + self.h(z)
        return s, sx*dx + sy*dy + self.dhd(z)*dz

    # === Private methods
    def _construct_A(self, x, y, A_init=None):
        A = torch.zeros_like(x) if A_init == None else A_init
        for j in range(self.J+1):
            for i in range(j+1):
                A = torch.vstack((A, torch.pow(x, i) * torch.pow(y, j-i)))
        AT = A[1:,:] if A_init == None else A
        return AT.T, AT

    def _solve_for_z(self, c):
        # TODO: potential NaN grad
        if self.b == 0:
            return c
        else:
            return (1. - torch.sqrt(1. - 4*self.b*c)) / (2*self.b)


class Mesh(Surface):
    """
    This is the linear mesh surface class, for freeform surfaces.
    
    The surface is parameterized as an implicit function f(x,y,z) = 0.
    For simplicity, we assume the surface function f(x,y,z) can be decomposed as:
    
    f(x,y,z) = g(x,y) + h(z),

    where g(x,y) and h(z) are explicit functions:
    
    g(x,y) is parameterized by its attribute c.
    h(z) = z.

    Args (new attributes):
        c: Surface rasterization array, i.e. the 2D discretization for the surface's height.
    """
    def __init__(self, r, d, size, c=None, is_square=False, device=torch.device('cpu')):
        Surface.__init__(self, r, d, is_square, device)
        if c is None:
            self.c = torch.zeros(size).to(device)
        # else:
        #     c_shape = size + np.array([self.px, self.py]) + 1
        #     c = np.asarray(c)
        #     if c.size != np.prod(c_shape):
        #         raise Exception('len(c) is not correct!')
        #     self.c = torch.tensor(c.reshape(*c_shape), dtype=torch.float).to(device)
        else:
            self.c = c
        self.size = torch.tensor(np.array(size), dtype=torch.float) # screen image dimension [pixel]
        self.size_np = size # screen image dimension [pixel]

    # === Common methods
    def g(self, x, y):
        return self._shading(x, y)
    
    def dgd(self, x, y):
        p = (torch.stack((x,y), axis=-1)/(2*self.r) + 0.5) * (self.size-1)
        p_floor = torch.floor(p).long()
        x0, y0 = p_floor[...,0], p_floor[...,1]
        s00, s01, s10, s11 = self._tex4(x0, y0)
        denominator = 2 * (2*self.r / self.size)
        return (s10 - s00 + s11 - s01) / denominator[0], (s01 - s00 + s11 - s10) / denominator[1]

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)

    def surface(self, x, y):
        return self._shading(x, y)

    def surface_derivatives(self, x, y):
        sx, sy = self.dgd(x, y)
        return sx, sy, -torch.ones_like(x)

    def surface_and_derivatives_dot_D(self, t, dx, dy, dz, ox, oy, z, A, B, C):
        #pylint: disable=unused-argument
        x = ox + t * dx
        y = oy + t * dy
        
        p = (torch.stack((x,y), axis=-1)/(2*self.r) + 0.5) * (self.size-1)
        p_floor = torch.floor(p).long()

        # linear interpolation
        x0, y0 = p_floor[...,0], p_floor[...,1]
        s00, s01, s10, s11 = self._tex4(x0, y0)
        w1 = p - p_floor
        w0 = 1. - w1
        s = (
            w0[...,0] * (w0[...,1] * s00 + w1[...,1] * s01) + 
            w1[...,0] * (w0[...,1] * s10 + w1[...,1] * s11)
        )
        denominator = 2 * (2*self.r / (self.size-1))
        sx = (s10 - s00 + s11 - s01) / denominator[0]
        sy = (s01 - s00 + s11 - s10) / denominator[1]
        return s - z, sx*dx + sy*dy - dz

    def reverse(self):
        self.c = -self.c

    # === Private methods
    def _tex(self, x0, y0, bmode=BoundaryMode.replicate): # texture indexing four pixels
        return tex(self.c, self.size_np, x0, y0, bmode)
    
    def _tex4(self, x0, y0, bmode=BoundaryMode.replicate): # texture indexing four pixels
        return tex4(self.c, self.size_np, x0, y0, bmode)
    
    def _shading(self, x, y, bmode=BoundaryMode.replicate, lmode=InterpolationMode.linear):
        if not torch.is_tensor(x):
            x = torch.tensor(x)
        if not torch.is_tensor(y):
            y = torch.tensor(y)
        p = (torch.stack((x,y), dim=-1).to(self.device)/(2*self.r) + 0.5) * (self.size-1)
        p_floor = torch.floor(p).long()

        if lmode is InterpolationMode.nearest:
            val = self._tex(p_floor[...,0], p_floor[...,1], bmode)
        elif lmode is InterpolationMode.linear:
            x0, y0 = p_floor[...,0], p_floor[...,1]
            s00, s01, s10, s11 = self._tex4(x0, y0, bmode)
            w1 = p - p_floor
            w0 = 1. - w1
            val = (
                w0[...,0] * (w0[...,1] * s00 + w1[...,1] * s01) + 
                w1[...,0] * (w0[...,1] * s10 + w1[...,1] * s11)
            )
        return val
    
class ThinLens(Surface):
    def __init__(self, r, d, f, is_square=False, device=torch.device('cpu')):
        """ Thin lens surface. 

        Args (new attributes):
            f: Focal length of the lens, positive for converging lens, negative for diverging lens.
        """
        Surface.__init__(self, r, d, is_square=is_square, device=device)
        self.f = torch.tensor([f], dtype=torch.float) if not hasattr(f, 'value') else f

    def ray_surface_intersection(self, ray, active = None):
        """ Solve ray-surface intersection and update rays.
        """
        # Solve intersection
        t = (self.d - ray.o[...,2]) / ray.d[...,2]
        new_o = ray.o + t.unsqueeze(-1) * ray.d
        valid = (torch.sqrt(new_o[...,0]**2 + new_o[...,1]**2) < self.r)

        if active is not None:
            valid = valid & active

        if hasattr(self, 'mask'):
            if not torch.is_tensor(self.mask):
                self.mask = torch.from_numpy(self.mask)

            shape_r, shape_c = self.mask.shape
            x_in_coor = (new_o[...,0] + self.r)/(2*self.r)*shape_r
            y_in_coor = (new_o[...,1] + self.r)/(2*self.r)*shape_c

            x_in_coor = torch.clip(x_in_coor, 0, shape_c-1).int()
            y_in_coor = torch.clip(y_in_coor, 0, shape_r-1).int()
            valid = valid & (self.mask[x_in_coor, y_in_coor] != 0.)



        # Update rays
        #new_o = ray.o + ray.d * t.unsqueeze(-1)
        
        #new_o[~valid] = ray.o[~valid]

        return valid, new_o
    
    def refract(self, ray):
        """ For a thin lens, all rays will converge to z = f plane. Therefore we trace the chief-ray (parallel-shift to surface center) to find the final convergence point for each ray. 
        
            For coherent ray tracing, we can think it as a Fresnel lens with infinite refractive index.
            (1) Lens maker's equation
            (2) Spherical lens function
        """
        # Comes in part from https://github.com/singer-yang/DeepLens

        forward = (ray.d[..., 2] > 0).all()
        forward = forward.value if hasattr(forward, 'value') else forward
        #print(forward)
        # Calculate convergence point
        if forward:
            t0 = self.f / ray.d[..., 2]
            xy_final = ray.d[..., :2] * t0.unsqueeze(-1)
            z_final = torch.full_like(xy_final[..., 0].unsqueeze(-1), self.d.item() + self.f.item())
            o_final = torch.cat([xy_final, z_final], dim=-1)
        else:
            t0 = - self.f / ray.d[..., 2]
            xy_final = ray.d[..., :2] * t0.unsqueeze(-1)
            z_final = torch.full_like(xy_final[..., 0].unsqueeze(-1), self.d.item() - self.f.item())
            o_final = torch.cat([xy_final, z_final], dim=-1)
        
        # New ray direction
        new_d = o_final - ray.o
        new_d = nnF.normalize(new_d, p=2, dim=-1)
        ray.d = new_d
        
        return True, new_d
    
    
    def g(self, x, y):
        return torch.zeros_like(x)
    
    def dgd(self, x, y):
        return torch.zeros_like(x), torch.zeros_like(x)

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)
    def surface(self, x, y):
        return self.g(x, y)
    def reverse(self):
        pass

class ThinLenslet(ThinLens):
    def __init__(self, r, r0, d, f, c0 = [0., 0.], is_square=False, approx = False, device=torch.device('cpu')):
        """ Thin lenslet surface. Consists of a circular lenslet with radius r0, centered at c0, and focal length f, on a plane non deviative surface.

        Args (new attributes):
            f: Focal length of the lenslet, positive for converging lens, negative for diverging lens.
            r0: Radius of the lenslet.
            c0: Center of the lenslet, in the form of [x, y].
            approx: If True, use a smooth mask to approximate the lenslet surface.
        """
        ThinLens.__init__(self, r, d, f, is_square=is_square, device=device)
        self.f = torch.tensor([f], dtype=torch.float, device=device) if not hasattr(f, 'value') else f
        # self.r0 = torch.nn.Parameter(torch.tensor([r0]))
        # self.c0 = torch.nn.Parameter(torch.tensor(c0))
        self.r0 = torch.tensor([r0], dtype=torch.float, device=device) if not hasattr(r0, 'value') else r0
        self.c0 = torch.tensor([c0[0], c0[1]], dtype=torch.float, device=device) if not hasattr(c0[0], 'value') else torch.tensor([c0[0].value, c0[1].value], dtype=torch.float, device=device)
        self.approx = approx
        self.temperature = 100.
        self.is_square = is_square

    
    def refract(self, ray):
        """ For a thin lens, all rays will converge to z = f plane. Therefore we trace the chief-ray (parallel-shift to surface center) to find the final convergence point for each ray. 
        
            For coherent ray tracing, we can think it as a Fresnel lens with infinite refractive index.
            (1) Lens maker's equation
            (2) Spherical lens function
        """
        forward = (ray.d[..., 2] > 0).all()
        #forward = forward.value if hasattr(forward, 'value') else forward

        forward = True if hasattr(forward, 'value') else forward #TODO change because it is not necessarily true but having troubles with torch2jax with this...
        #print("Forward: ", forward)

        def forward_path(ray):
            t0 = self.f / ray.d[..., 2]
            xy_final = ray.d[..., :2] * t0.unsqueeze(-1)
            if not (hasattr(self.d, 'value') and hasattr(self.f, 'value')):
                z_final = torch.full_like(xy_final[..., 0].unsqueeze(-1), self.d.item() + self.f.item())
            else:
                z_final = torch.full_like(xy_final[..., 0].unsqueeze(-1), self.d.value + self.f.value)
            o_final = torch.cat([xy_final, z_final], dim=-1)
            return t0, xy_final, z_final, o_final
        
        def backward_path(ray):
            t0 = - self.f / ray.d[..., 2]
            xy_final = ray.d[..., :2] * t0.unsqueeze(-1)
            if not (hasattr(self.d, 'value') and hasattr(self.f, 'value')):
                z_final = torch.full_like(xy_final[..., 0].unsqueeze(-1), self.d.item() - self.f.item())
            else:
                z_final = torch.full_like(xy_final[..., 0].unsqueeze(-1), self.d.value - self.f.value)
            o_final = torch.cat([xy_final, z_final], dim=-1)
            return t0, xy_final, z_final, o_final

        if not hasattr(forward, 'value'):
            # Calculate convergence point
            if forward:
                t0, xy_final, z_final, o_final = forward_path(ray)
            else:
                t0, xy_final, z_final, o_final = backward_path(ray)
        else:
            t0, xy_final, z_final, o_final = forward.cond(lambda: forward_path(ray, xy_final), lambda: backward_path(ray, xy_final))

        # New ray direction  
        self.is_square = self.is_square.value if hasattr(self.is_square, 'value') else self.is_square
        if self.is_square:
            new_d = ray.d.clone()

            self.approx = self.approx.value if hasattr(self.approx, 'value') else self.approx
            if self.approx:
                # Modify the computation using a smooth mask:
                distance = torch.abs(ray.o[..., 0] - self.c0[0] + 1e-8) + torch.abs(ray.o[..., 1] - self.c0[1] + 1e-8)
                
                mask = torch.sigmoid((self.r0 - distance) * self.temperature).unsqueeze(-1)

                new_d = mask * (o_final - ray.o) + (1 - mask) * new_d
            else:
                new_d = torch.where((torch.abs(ray.o[...,0] - self.c0[0]) <= self.r0 or torch.abs(ray.o[...,1] - self.c0[1]) <= self.r0).unsqueeze(-1), o_final - ray.o, new_d)
            new_d = nnF.normalize(new_d, p=2, dim=-1)
            ray.d = new_d

            
        else:
            new_d = ray.d.clone()
            self.approx = self.approx.value if hasattr(self.approx, 'value') else self.approx
            if self.approx:
                # Modify the computation using a smooth mask:
                distance = torch.sqrt(torch.square(ray.o[..., 0] - self.c0[0]) + 
                torch.square(ray.o[..., 1] - self.c0[1])+1e-8)
                #print("Distance: ", distance)
                mask = torch.sigmoid((self.r0 - distance) * self.temperature).unsqueeze(-1)
                new_d = mask * (o_final - ray.o) + (1 - mask) * new_d
            else:
                new_d = torch.where((torch.sqrt(torch.square(ray.o[...,0] - self.c0[0]) + torch.square(ray.o[...,1] - self.c0[1])) <= self.r0).unsqueeze(-1), o_final - ray.o, new_d)
            new_d = nnF.normalize(new_d, p=2, dim=-1)
            ray.d = new_d

        
        return True, new_d
    
    
    def g(self, x, y):
        return torch.zeros_like(x)
    
    def dgd(self, x, y):
        return torch.zeros_like(x), torch.zeros_like(x)

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)
    def surface(self, x, y):
        return self.g(x, y)
    def reverse(self):
        pass
    
class FocusThinLens(ThinLens):
    def __init__(self, r, d, f, is_square=False, device=torch.device('cpu')):
        """ Thin lens surface that will always focus regardless of the angle of incoming rays. 

        Args (new attributes):
            f: Focal length of the lens, positive for converging lens, negative for diverging lens.
        """
        ThinLens.__init__(self, r, d, f, is_square=is_square, device=device)

    def refract(self, ray):
        """ For a thin lens, rays will always focus to the middle of the focal plane

            For coherent ray tracing, we can think it as a Fresnel lens with infinite refractive index.
            (1) Lens maker's equation
            (2) Spherical lens function
        """
        forward = (ray.d[..., 2] > 0).all()
        # Calculate convergence point
        if forward:
            xy_final = ray.d[..., :2]
            z_final = torch.full_like(torch.zeros_like(xy_final[..., 0].unsqueeze(-1)), self.d.item() + self.f.item())
            o_final = torch.cat([torch.zeros_like(xy_final), z_final], dim=-1)
        else:
            xy_final = ray.d[..., :2]
            z_final = torch.full_like(torch.zeros_like(xy_final[..., 0].unsqueeze(-1)), self.d.item() - self.f.item())
            o_final = torch.cat([torch.zeros_like(xy_final), z_final], dim=-1)
        # New ray direction
        new_d = o_final - ray.o
        new_d = nnF.normalize(new_d, p=2, dim=-1)
        ray.d = new_d
        
        return True, new_d

class Blackbox(Surface):
    def __init__(self, r, d, model_name, model_path, model_reverse_name = None, z_in = -1, z_out = 1, mode = "forward", is_square=True, device=torch.device('cpu')):
        """ Proxy surface. Will deflect and move rays based on an outside proxy model.
        You need to save the kwargs used to create the model along the parameters in model_path, as well as the spatial normalization factor.
        z_in and z_out are determined by how the model was trained.
        z_in (negative) should be equal in absolute value to the distance between the input plane and the start of the blackbox, as well as the distance between end of blackbox and the output plane.
        z_out is the distance between the start of the blackbox and the output plane.
        Meaning, z_out + z_in is the thickness of the blackbox.
        Example:
            class myNN(nn.Module):
            def __init__(self, dense1=128, dense2=64, dense3=32):
                super().__init__()
                self.kwargs = {'dense1': dense1, 'dense2': dense2, 'dense3': dense3}
                self.MLP = nn.Sequential(
                    nn.Linear(dense1, dense2),
                    nn.ReLU(),
                    nn.Linear(dense2, dense3),
                    nn.ReLU(),
                    nn.Linear(dense3, 1))
        
            torch.save([model.kwargs, normalize_factor, model.state_dict()], path)
            kwargs, normalize_factor, state = torch.load(path)
            model = myNN(**kwargs)
            model.load_state_dict(state)


        Args (new attributes):
            model (string): The proxy model class name.
            model_path (path): Path to the proxy model.
            model_reverse (string, Optional): If the model structure is different in reverse mode, provide the class name here.
            z_in (float): Distance between input of rays, and start of blackbox. Determined by how the model was trained. z_in should be <=0. If unsure, default to 0.
            z_out (float): Distance between start of blackbox, and output of rays. Determined by how the model was trained. z_out should be >=0. If unsure, z_out = z distance between first plane and last plane of the approximated element.
            mode (string): "forward" or "backward" mode.
        """

        Surface.__init__(self, r, d, is_square=is_square, device=device)
        self.model_path = model_path
        self.mode = mode
        self.model_class = model_name

        kwargs, normalize_factor, state = torch.load(model_path + mode + ".pt", map_location=device)

        self.model_reverse = model_reverse_name if model_reverse_name is not None else model_name        
        self.model = match_class(self.model_class)
        self.model = self.model(**kwargs).to(device)

        # state = torch.load("/home/lpaillet/Documents/Codes/DiffCassiSim/proxy_raytracing/good_model/zemax_log_test1_zemax_train_kowa_20260130_1543_new_forward_first.pt", map_location = device)

        self.model.load_state_dict(state)
        self.model.eval()

        self.z_in = z_in
        self.z_out = z_out
        self.normalize_factor = normalize_factor

    def entry_plane_position(self, ray) :
        # Solve intersection
        t = (self.d + self.z_in - ray.o[...,2]) / ray.d[...,2]
        new_o = ray.o + ray.d * t.unsqueeze(-1)
        return new_o
    
    def ray_surface_intersection(self, ray, active = None):
        """ Solve ray-surface intersection and update rays.
        """

        # print("d : ", self.d, "model path : ", self.model_path, "mode : ", self.mode)

        # Solve intersection
        t = (self.d + self.z_in - ray.o[...,2]) / ray.d[...,2]
        new_o = ray.o + ray.d * t.unsqueeze(-1)

        if self.is_square:
            valid = ( (torch.abs(new_o[...,0]) < self.r) & (torch.abs(new_o[...,1]) < self.r) )
        else:
            valid = (torch.sqrt(new_o[...,0]**2 + new_o[...,1]**2) < self.r)

        if active is not None:
            valid = valid & active

        if hasattr(self, 'mask'):
            if not torch.is_tensor(self.mask):
                self.mask = torch.from_numpy(self.mask)

            shape_r, shape_c = self.mask.shape
            x_in_coor = (new_o[...,0] + self.r)/(2*self.r)*shape_r
            y_in_coor = (new_o[...,1] + self.r)/(2*self.r)*shape_c

            x_in_coor = torch.clip(x_in_coor, 0, shape_c-1).int()
            y_in_coor = torch.clip(y_in_coor, 0, shape_r-1).int()
            valid = valid & (self.mask[x_in_coor, y_in_coor] != 0.)

        # Update rays
        new_o[..., 2] += self.z_out - self.z_in
        # print("old d: ", ray.d[..., 2])
        if isinstance(ray.wavelength, float):
            ray.wavelength = torch.tensor(ray.wavelength, device=self.device)
        wavelength = (ray.wavelength.unsqueeze(0) if ray.wavelength.ndim == 0 else ray.wavelength).unsqueeze(-1)
        if (wavelength.shape[0] != new_o.shape[0]) and (new_o.ndim > 1):
            wavelength = wavelength.repeat(new_o.shape[0]//wavelength.shape[0], 1)
        if (wavelength.ndim > 1) and (new_o.ndim > 2) and (wavelength.shape[1] != new_o.shape[1]):
            wavelength = wavelength.repeat(1, new_o.shape[1]//wavelength.shape[1]).unsqueeze(-1)

        
        dir = nnF.normalize(ray.d, p=2, dim=-1)

        # input = torch.cat([1/self.normalize_factor * new_o[..., :2], dir[..., :2], wavelength, valid.unsqueeze(-1)], dim=-1)

        if new_o.ndim == 1:
            new_o = new_o.unsqueeze(0)
        elif new_o.ndim >= 3 :
            new_o = torch.flatten(new_o, start_dim=0, end_dim = new_o.ndim-2)
        
        if dir.ndim == 1:
            dir = dir.unsqueeze(0)
        elif dir.ndim >= 3 :
            dir = torch.flatten(dir, start_dim=0, end_dim = dir.ndim-2)
        
        if valid.ndim == 0:
            valid_input = valid.unsqueeze(0)
        elif valid.ndim >= 2 :
            valid_input = torch.flatten(valid.clone())
        else:
            valid_input = valid.clone()

        valid_input = valid_input.unsqueeze(-1)

        if wavelength.ndim >= 3:
            wavelength = torch.flatten(wavelength, start_dim=0, end_dim = wavelength.ndim-2)

        # input = torch.cat([(new_o.unsqueeze(0) if new_o.ndim == 1 else new_o)[..., :2], (dir.unsqueeze(0) if dir.ndim == 1 else dir)[..., :2], wavelength, (valid.unsqueeze(0) if valid.ndim == 0 else valid).unsqueeze(-1)], dim=-1)

        input = torch.cat([new_o[..., :2], dir[..., :2], wavelength, valid_input], dim=-1)

        # print("Input blackbox : ", input)

        # print("Ray in trace o :", new_o, " d: ", dir)
        # print("Input to proxy model: ", input)
        output_ray = self.model(input, normalize_factor = self.normalize_factor) 
        # new_o[..., :2] = self.normalize_factor*output_ray[..., :2]
        new_o[..., :2] = output_ray[..., :2]

        # print("Output from proxy model: ", output_ray)
        
        # print("Output ray: ", new_o[:5, :2] if new_o.ndim > 1 else None)

        dir_z = torch.sqrt(1. - output_ray[...,2]**2 - output_ray[...,3]**2 + 1e-8)
        self.new_d = torch.cat([output_ray[..., 2:4], dir_z.unsqueeze(-1)], dim=-1)

        # print("new d: ", self.new_d[..., 2])
        self.valid_d = (output_ray[..., -1] > 0.5).reshape(valid.shape)
        
        return valid, new_o
    
    def refract(self, ray):
        """ Update ray directions based on the proxy model. Already calculated in ray-surface intersection.
        """
        
        return self.valid_d, self.new_d
    
    def reverse(self):
        if self.mode == "forward":
            self.mode = "backward"
        elif self.mode == "backward":
            self.mode = "forward"

        # self.z_in = -self.z_out
        # self.z_out = -self.z_in
        # self.z_in = - self.z_in
        # self.z_out = - self.z_out

        kwargs, normalize_factor, state = torch.load(self.model_path + self.mode + ".pt", map_location=self.device)

        self.model = match_class(self.model_reverse)
        self.model_class, self.model_reverse = self.model_reverse, self.model_class
        self.model = self.model(**kwargs).to(self.device)

        # state = torch.load("/home/lpaillet/Documents/Codes/DiffCassiSim/proxy_raytracing/good_model/zemax_log_test1_zemax_train_kowa_20260130_1543_new_backward_first.pt", map_location = self.device)

        self.model.load_state_dict(state)
        self.model.eval()

        self.normalize_factor = normalize_factor

    def g(self, x, y):
        return torch.zeros_like(x)
    
    def dgd(self, x, y):
        return torch.zeros_like(x), torch.zeros_like(x)

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)
    
    def surface(self, x, y):
        return self.g(x, y)

    def surface_with_offset_end(self, x, y):
        return self.surface(x, y) + self.d + self.z_out + self.z_in

    def surface_with_offset_start_plane(self, x, y):
        return self.surface(x, y) + self.d + self.z_in
    
    def surface_with_offset_end_plane(self, x, y):
        return self.surface(x, y) + self.d + self.z_out
        
        


class Mirror(Surface):
    def __init__(self, r, d, is_square=False, device=torch.device('cpu')):
        """ Mirror surface. Will reflect rays back to the opposite direction.
        """
        Surface.__init__(self, r, d, is_square=is_square, device=device)
    
    def ray_surface_intersection(self, ray, active=None):
        """
        Computes ray-surface intersection, one of the most crucial functions in this class.
        Given ray(s) and an activity mask, the function computes the intersection point(s),
        and determines if the intersection is valid, and update the active mask accordingly. 
        
        Args:
            ray: Rays.
            active: The initial active mask.

        Returns:
            valid_o: The updated active mask (if the current ray is physically active in tracing).
            local: The computed intersection point(s).
        """
        solution_found, local = self.newtons_method(ray.maxt, ray.o, ray.d)
        
        valid_o = solution_found & self.is_valid(local[...,0:2])
        if active is not None:
            valid_o = active & valid_o

        if hasattr(self, 'mask'):
            if not torch.is_tensor(self.mask):
                self.mask = torch.from_numpy(self.mask)

            shape_r, shape_c = self.mask.shape
            x_in_coor = (local[...,0] + self.r)/(2*self.r)*shape_r
            y_in_coor = (local[...,1] + self.r)/(2*self.r)*shape_c

            x_in_coor = torch.clip(x_in_coor, 0, shape_c-1).int()
            y_in_coor = torch.clip(y_in_coor, 0, shape_r-1).int()
            valid_o = valid_o & (self.mask[x_in_coor, y_in_coor] != 0.)

        return valid_o, local
    
    def refract(self, ray):
        """ For a thin lens, all rays will converge to z = f plane. Therefore we trace the chief-ray (parallel-shift to surface center) to find the final convergence point for each ray. 
        
            For coherent ray tracing, we can think it as a Fresnel lens with infinite refractive index.
            (1) Lens maker's equation
            (2) Spherical lens function
        """        
        # New ray direction
        new_d = ray.d.clone()
        new_d[..., 2] = -new_d[..., 2]
        new_d = nnF.normalize(new_d, p=2, dim=-1)
        ray.d = new_d
        
        return True, new_d
    
    
    def g(self, x, y):
        return torch.zeros_like(x)
    
    def dgd(self, x, y):
        return torch.zeros_like(x), torch.zeros_like(x)

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)
    def surface(self, x, y):
        return self.g(x, y)
    def reverse(self):
        pass

class FakeScreen(Surface):
    def __init__(self, r, d, is_square=False, device=torch.device('cpu')):
        """ Surface to show the sensor. 
        """
        Surface.__init__(self, r, d, is_square=is_square, device=device)

    def g(self, x, y):
        return torch.zeros_like(x)
    
    def dgd(self, x, y):
        return torch.zeros_like(x), torch.zeros_like(x)

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)
    def surface(self, x, y):
        return self.g(x, y)
    def reverse(self):
        pass

class Aperture(Surface):
    def __init__(self, r, d, is_square=False, device=torch.device('cpu')):
        """ Surface to show the sensor. 
        """
        Surface.__init__(self, r, d, is_square=is_square, device=device)

    def g(self, x, y):
        return torch.zeros_like(x)
    
    def refract(self, ray):
        return True, ray.d
    
    def dgd(self, x, y):
        return torch.zeros_like(x), torch.zeros_like(x)

    def h(self, z):
        return -z

    def dhd(self, z):
        return -torch.ones_like(z)
    def surface(self, x, y):
        return self.g(x, y)
    def reverse(self):
        pass
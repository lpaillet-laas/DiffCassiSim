import sys, inspect
import torch.nn as nn
import torch

def match_class(class_name):
    clsmembers = inspect.getmembers(sys.modules[__name__], inspect.isclass)
    for name, cls in clsmembers:
        if name.lower() == class_name.lower():
            return cls
    raise ValueError(f"Class '{class_name}' not found in module.")

class XYModel(nn.Module):
    def __init__(self, shared_sizes=[128, 64], xy_sizes=[64, 32], dxdy_sizes=[64, 32], clf_sizes=[32]):
        super().__init__()
        self.kwargs = {
            'shared_sizes': shared_sizes,
            'xy_sizes': xy_sizes,
            'dxdy_sizes': dxdy_sizes,
            'clf_sizes': clf_sizes
        }

        # Shared base network
        shared_layers = []
        prev_size = 6  # Input features: x, y, dx, dy, lambda, valid
        for hidden_size in shared_sizes:
            shared_layers.extend([nn.Linear(prev_size, hidden_size), nn.ReLU()])
            prev_size = hidden_size
        self.shared_base = nn.Sequential(*shared_layers)
        shared_output_size = prev_size  # Output size of shared base

        # Branch for (x, y) regression
        xy_layers = []
        xy_prev_size = shared_output_size
        for hidden_size in xy_sizes:
            xy_layers.extend([nn.Linear(xy_prev_size, hidden_size), nn.ReLU()])
            xy_prev_size = hidden_size
        self.xy_branch = nn.Sequential(*xy_layers)
        self.xy_head = nn.Linear(xy_prev_size, 2)  # Predict x, y

        # Branch for (dx, dy) regression
        dxdy_layers = []
        dxdy_prev_size = shared_output_size
        for hidden_size in dxdy_sizes:
            dxdy_layers.extend([nn.Linear(dxdy_prev_size, hidden_size), nn.ReLU()])
            dxdy_prev_size = hidden_size
        self.dxdy_branch = nn.Sequential(*dxdy_layers)
        self.dxdy_head = nn.Linear(dxdy_prev_size, 2)  # Predict dx, dy

        # Classification branch for validity
        clf_layers = []
        clf_prev_size = 6
        for hidden_size in clf_sizes:
            clf_layers.extend([nn.Linear(clf_prev_size, hidden_size), nn.ReLU()])
            clf_prev_size = hidden_size
        self.clf_branch = nn.Sequential(*clf_layers)
        self.clf_head = nn.Sequential(
            nn.Linear(clf_prev_size, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        shared_features = self.shared_base(x)

        xy_features = self.xy_branch(shared_features)
        out_xy = self.xy_head(xy_features)

        dxdy_features = self.dxdy_branch(shared_features)
        out_dxdy = self.dxdy_head(dxdy_features)

        clf_features = self.clf_branch(x)
        out_clf = (1-(x[:, 5] == 0.).float()).unsqueeze(1) * self.clf_head(clf_features)  # Gating with valid input
        # Pass through lambda (not predicted)
        out_lambda = x[:, 4].unsqueeze(1)

        return torch.cat([out_xy, out_dxdy, out_lambda, out_clf], dim=1)
    
def transfo_pos_xy2r(x, y):
    r = torch.sqrt(x**2 + y**2)
    theta = torch.arctan2(y, x)
    return torch.stack([r, theta], dim=1)

def transfo_pos_r2xy(r, theta):
    x = r*torch.cos(theta)
    y = r*torch.sin(theta)
    return torch.stack([x, y], dim=1)

def rotation_matrix(theta):
    # x,y base -> Cartesian
    if theta.ndim == 0:
        R = torch.tensor([[torch.cos(theta), -torch.sin(theta), 0],
                            [torch.sin(theta), torch.cos(theta), 0],
                            [0, 0, 1]], device=theta.device)
    else:
        R = torch.zeros((theta.shape[0], 3, 3), device=theta.device)
        R[:, 0, 0] = torch.cos(theta)
        R[:, 0, 1] = -torch.sin(theta)
        R[:, 1, 0] = torch.sin(theta)
        R[:, 1, 1] = torch.cos(theta)
        R[:, 2, 2] = 1.
    return R

def inverse_rotation_matrix(theta):
    # Cartesian -> x,y base
    if theta.ndim == 0:
        R = torch.tensor([[torch.cos(theta), torch.sin(theta), 0],
                        [-torch.sin(theta), torch.cos(theta), 0],
                        [0, 0, 1]], device=theta.device)
    else:
        R = torch.zeros((theta.shape[0], 3, 3), device=theta.device)
        R[:, 0, 0] = torch.cos(theta)
        R[:, 0, 1] = torch.sin(theta)
        R[:, 1, 0] = -torch.sin(theta)
        R[:, 1, 1] = torch.cos(theta)
        R[:, 2, 2] = 1.
    return R


def transform_ray_to_ref(x, y, d, theta = None):
    if theta is None:
        theta = transfo_pos_xy2r(x, y)[:, 1]
    inverse_rot = inverse_rotation_matrix(theta)
    if d.shape[1] == 2:
        inverse_rot = inverse_rot[:, :2, :2]
    d_rot = torch.einsum('ijk,ik->ij', inverse_rot, d)
    return d_rot

def transform_ray_to_cart_r(r, theta, d):
    rot = rotation_matrix(theta)
    if d.shape[1] == 2:
        rot = rot[:, :2, :2]
    d_rot = torch.einsum('ijk,ik->ij', rot, d)
    return d_rot
    
def compose_cos_sin(cos_in, sin_in, cos_out, sin_out):
    # cos(\theta_in + \theta_out) = cos(\theta_in)cos(\theta_out) - sin(\theta_in)sin(\theta_out)
    # sin(\theta_in + \theta_out) = sin(\theta_in)cos(\theta_out) + cos(\theta_in)sin(\theta_out)

    cos_res = cos_in*cos_out - sin_in*sin_out
    sin_res = sin_in*cos_out + cos_in*sin_out
    return torch.cat([cos_res.unsqueeze(1), sin_res.unsqueeze(1)], dim=1)

class RThetaModel(nn.Module):
    def __init__(self, shared_sizes=[128, 64], rt_sizes=[64, 32], uv_sizes=[64, 32], clf_sizes=[32]):
        super().__init__()

        self.kwargs = {'shared_sizes': shared_sizes,
                       'rt_sizes': rt_sizes,
                       'uv_sizes': uv_sizes,
                       'clf_sizes': clf_sizes}
        # Shared base network
        shared_layers = []
        prev_size = 5  # Input features: x, y, dx, dy, lambda, valid
        for hidden_size in shared_sizes:
            shared_layers.extend([nn.Linear(prev_size, hidden_size), nn.ReLU()])
            prev_size = hidden_size
        self.shared_base = nn.Sequential(*shared_layers)
        shared_output_size = prev_size  # Output size of shared base

        # Branch for (x, y) regression
        rt_layers = []
        rt_prev_size = shared_output_size
        for hidden_size in rt_sizes:
            rt_layers.extend([nn.Linear(rt_prev_size, hidden_size), nn.ReLU()])
            rt_prev_size = hidden_size
        self.rt_branch = nn.Sequential(*rt_layers)
        self.rt_head = nn.Linear(rt_prev_size, 3)  # Predict r, cos(theta), sin(theta)

        # Branch for (dx, dy) regression
        uv_layers = []
        uv_prev_size = shared_output_size
        for hidden_size in uv_sizes:
            uv_layers.extend([nn.Linear(uv_prev_size, hidden_size), nn.ReLU()])
            uv_prev_size = hidden_size
        self.uv_branch = nn.Sequential(*uv_layers)
        self.uv_head = nn.Linear(uv_prev_size, 2)  # Predict u, v

        # Classification branch for validity
        clf_layers = []
        clf_prev_size = 5
        for hidden_size in clf_sizes:
            clf_layers.extend([nn.Linear(clf_prev_size, hidden_size), nn.ReLU()])
            clf_prev_size = hidden_size
        self.clf_branch = nn.Sequential(*clf_layers)
        self.clf_head = nn.Sequential(
            nn.Linear(clf_prev_size, 1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus(beta=0.5)

    def forward(self, x):
        shared_features = self.shared_base(x[:, [0, 2, 3, 4, 5]])
        
        rt_features = self.rt_branch(shared_features)
        out_rt = self.rt_head(rt_features)
        #out_rt[:, 0] = self.relu(out_rt[:, 0])

        #print(out_rt[0, 0])
        out0_rt = ((out_rt[:, 0])**2).unsqueeze(1)  # Ensure positive radius
        #out0_rt = out_rt[:, 0].unsqueeze(1)  # r
        out1_rt = out_rt[:, 1:3]  # cos(theta), sin(theta)
        norm = torch.sqrt(out1_rt[:, 0]**2 + out1_rt[:, 1]**2) + 1e-8
        out1_rt = out1_rt / norm.unsqueeze(1)  # Normalize to unit circle

        out_rt = torch.cat([out0_rt, out1_rt], dim=1)
        
        uv_features = self.uv_branch(shared_features)
        out_uv = self.uv_head(uv_features)
        
        clf_features = self.clf_branch(x[:, [0, 2, 3, 4, 5]])
        out_clf = (1-(x[:, 5] == 0.).float()).unsqueeze(1) * self.clf_head(clf_features)  # Gating with valid input
        # Pass through lambda (not predicted)
        out_lambda = x[:, 4].unsqueeze(1)
        
        return torch.cat([out_rt, out_uv, out_lambda, out_clf], dim=1)

    def predict(self, x, normalize_factor = None): 
        if normalize_factor is None:
            normalize_factor = 1.0
        
        with torch.no_grad():
            # x : [x, y, dx, dy, lambda, valid]

            if x.dim() == 1:
                x = x.unsqueeze(0)

            ###### Convert input to r, theta ######

            r_theta = transfo_pos_xy2r(x[:, 0], x[:, 1])
            d_rot = transform_ray_to_ref(x[:, 0], x[:, 1], x[:, 2:4])[:, :2]
            x_transformed = torch.cat([r_theta, d_rot, x[:, 4:]], dim=1)

            x_transformed[:, 4] /= 1000
            x_transformed[:, 0] /= normalize_factor

            # print("Transformed input : ", x_transformed)

            #######################################

            pred = self.forward(x_transformed)

            # Add theta_in to theta_out
            new_pred = pred.clone()
            new_pred[:, 1:3] = compose_cos_sin(torch.cos(x_transformed[:, 1]), torch.sin(x_transformed[:, 1]), pred[:, 1], pred[:, 2])
            pred = new_pred
            theta = torch.atan2(pred[:, 2], pred[:, 1])

            updated_pred =  torch.cat([normalize_factor*pred[:, 0].unsqueeze(1), theta.unsqueeze(1), pred[:, 3:]], dim=1)

            # print("Updated pred : ", updated_pred)

            # Convert output to x, y
            out_xy = transfo_pos_r2xy(updated_pred[:, 0], updated_pred[:, 1])
            out_dxy = transform_ray_to_cart_r(updated_pred[:, 0], updated_pred[:, 1], updated_pred[:, 2:4])
            final_pred = torch.cat([out_xy, out_dxy, updated_pred[:, 4:]], dim=1)

            final_pred[:, 4] *= 1000

            return final_pred
    
    def __call__(self, x, normalize_factor = None):
        return self.predict(x, normalize_factor=normalize_factor)
    
class RThetaModelNew(nn.Module):
    def __init__(self, shared_sizes=[128, 64], rt_sizes=[64, 32], uv_sizes=[64, 32], clf_sizes=[32]):
        super().__init__()

        self.kwargs = {'shared_sizes': shared_sizes,
                       'rt_sizes': rt_sizes,
                       'uv_sizes': uv_sizes,
                       'clf_sizes': clf_sizes}
        # Shared base network
        shared_layers = []
        prev_size = 4  # Input features: x, y, dx, dy, lambda, valid
        for hidden_size in shared_sizes:
            shared_layers.extend([nn.Linear(prev_size, hidden_size), nn.ReLU()])
            prev_size = hidden_size
        self.shared_base = nn.Sequential(*shared_layers)
        shared_output_size = prev_size  # Output size of shared base

        # Branch for (x, y) regression
        rt_layers = []
        rt_prev_size = shared_output_size
        for hidden_size in rt_sizes:
            rt_layers.extend([nn.Linear(rt_prev_size, hidden_size), nn.ReLU()])
            rt_prev_size = hidden_size
        self.rt_branch = nn.Sequential(*rt_layers)
        self.rt_head = nn.Linear(rt_prev_size, 3)  # Predict r, cos(theta), sin(theta)

        # Branch for (dx, dy) regression
        uv_layers = []
        uv_prev_size = shared_output_size
        for hidden_size in uv_sizes:
            uv_layers.extend([nn.Linear(uv_prev_size, hidden_size), nn.ReLU()])
            uv_prev_size = hidden_size
        self.uv_branch = nn.Sequential(*uv_layers)
        self.uv_head = nn.Linear(uv_prev_size, 2)  # Predict u, v

        # Classification branch for validity
        clf_layers = []
        clf_prev_size = 4
        for hidden_size in clf_sizes:
            clf_layers.extend([nn.Linear(clf_prev_size, hidden_size), nn.ReLU()])
            clf_prev_size = hidden_size
        self.clf_branch = nn.Sequential(*clf_layers)
        self.clf_head = nn.Sequential(
            nn.Linear(clf_prev_size, 1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus(beta=0.5)

    def forward(self, x):
        shared_features = self.shared_base(x[:, [0, 2, 3, 4]])
        
        rt_features = self.rt_branch(shared_features)
        out_rt = self.rt_head(rt_features)
        #out_rt[:, 0] = self.relu(out_rt[:, 0])

        #print(out_rt[0, 0])
        out0_rt = ((out_rt[:, 0])**2).unsqueeze(1)  # Ensure positive radius
        # out0_rt = out_rt[:, 0].unsqueeze(1)  # r


        out1_rt = out_rt[:, 1:3]  # cos(theta), sin(theta)
        norm = torch.sqrt(out1_rt[:, 0]**2 + out1_rt[:, 1]**2) + 1e-8
        out1_rt = out1_rt / norm.unsqueeze(1)  # Normalize to unit circle

        out_rt = torch.cat([out0_rt, out1_rt], dim=1)
        
        uv_features = self.uv_branch(shared_features)
        out_uv = self.uv_head(uv_features)
        
        clf_features = self.clf_branch(x[:, [0, 2, 3, 4]])
        out_clf = (1-(x[:, 5] == 0.).float()).unsqueeze(1) * self.clf_head(clf_features)  # Gating with valid input
        # Pass through lambda (not predicted)
        out_lambda = x[:, 4].unsqueeze(1)
        
        return torch.cat([out_rt, out_uv, out_lambda, out_clf], dim=1)
    
    def predict(self, x, normalize_factor = None): 
        if normalize_factor is None:
            normalize_factor = 1.0
        
        self.eval()
        # x : [x, y, dx, dy, lambda, valid]

        if x.dim() == 1:
            x = x.unsqueeze(0)

        ###### Convert input to r, theta ######

        r_theta = transfo_pos_xy2r(x[:, 0], x[:, 1])
        d_rot = transform_ray_to_ref(x[:, 0], x[:, 1], x[:, 2:4])[:, :2]
        x_transformed = torch.cat([r_theta, d_rot, x[:, 4:]], dim=1)
        
        x_transformed[:, 4] /= 1000
        x_transformed[:, 0] /= normalize_factor

        # print("Transformed input : ", x_transformed)

        #######################################
        pred = self.forward(x_transformed)

        # Add theta_in to theta_out
        new_pred = pred.clone()
        new_pred[:, 1:3] = compose_cos_sin(torch.cos(x_transformed[:, 1]), torch.sin(x_transformed[:, 1]), pred[:, 1], pred[:, 2])
        pred = new_pred
        theta = torch.atan2(pred[:, 2], pred[:, 1])

        updated_pred =  torch.cat([normalize_factor*pred[:, 0].unsqueeze(1), theta.unsqueeze(1), pred[:, 3:]], dim=1)

        # print("Updated pred : ", updated_pred)

        # Convert output to x, y
        out_xy = transfo_pos_r2xy(updated_pred[:, 0], updated_pred[:, 1])
        # print("out_d : ", updated_pred[:, 2:4])
        out_dxy = transform_ray_to_cart_r(updated_pred[:, 0], updated_pred[:, 1], updated_pred[:, 2:4])
        final_pred = torch.cat([out_xy, out_dxy, updated_pred[:, 4:]], dim=1)

        final_pred[:, 4] *= 1000

        return final_pred
    
    def __call__(self, x, normalize_factor = None):
        return self.predict(x, normalize_factor=normalize_factor)
    
class RThetaModelNewWoSquare(nn.Module):
    def __init__(self, shared_sizes=[128, 64], rt_sizes=[64, 32], uv_sizes=[64, 32], clf_sizes=[32]):
        super().__init__()

        self.kwargs = {'shared_sizes': shared_sizes,
                       'rt_sizes': rt_sizes,
                       'uv_sizes': uv_sizes,
                       'clf_sizes': clf_sizes}
        # Shared base network
        shared_layers = []
        prev_size = 4  # Input features: x, y, dx, dy, lambda, valid
        for hidden_size in shared_sizes:
            shared_layers.extend([nn.Linear(prev_size, hidden_size), nn.ReLU()])
            prev_size = hidden_size
        self.shared_base = nn.Sequential(*shared_layers)
        shared_output_size = prev_size  # Output size of shared base

        # Branch for (x, y) regression
        rt_layers = []
        rt_prev_size = shared_output_size
        for hidden_size in rt_sizes:
            rt_layers.extend([nn.Linear(rt_prev_size, hidden_size), nn.ReLU()])
            rt_prev_size = hidden_size
        self.rt_branch = nn.Sequential(*rt_layers)
        self.rt_head = nn.Linear(rt_prev_size, 3)  # Predict r, cos(theta), sin(theta)

        # Branch for (dx, dy) regression
        uv_layers = []
        uv_prev_size = shared_output_size
        for hidden_size in uv_sizes:
            uv_layers.extend([nn.Linear(uv_prev_size, hidden_size), nn.ReLU()])
            uv_prev_size = hidden_size
        self.uv_branch = nn.Sequential(*uv_layers)
        self.uv_head = nn.Linear(uv_prev_size, 2)  # Predict u, v

        # Classification branch for validity
        clf_layers = []
        clf_prev_size = 4
        for hidden_size in clf_sizes:
            clf_layers.extend([nn.Linear(clf_prev_size, hidden_size), nn.ReLU()])
            clf_prev_size = hidden_size
        self.clf_branch = nn.Sequential(*clf_layers)
        self.clf_head = nn.Sequential(
            nn.Linear(clf_prev_size, 1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus(beta=0.5)

    def forward(self, x):
        shared_features = self.shared_base(x[:, [0, 2, 3, 4]])
        
        rt_features = self.rt_branch(shared_features)
        out_rt = self.rt_head(rt_features)
        #out_rt[:, 0] = self.relu(out_rt[:, 0])

        #print(out_rt[0, 0])
        # out0_rt = ((out_rt[:, 0])**2).unsqueeze(1)  # Ensure positive radius
        out0_rt = out_rt[:, 0].unsqueeze(1)  # r


        out1_rt = out_rt[:, 1:3]  # cos(theta), sin(theta)
        norm = torch.sqrt(out1_rt[:, 0]**2 + out1_rt[:, 1]**2) + 1e-8
        out1_rt = out1_rt / norm.unsqueeze(1)  # Normalize to unit circle

        out_rt = torch.cat([out0_rt, out1_rt], dim=1)
        
        uv_features = self.uv_branch(shared_features)
        out_uv = self.uv_head(uv_features)
        
        clf_features = self.clf_branch(x[:, [0, 2, 3, 4]])
        out_clf = (1-(x[:, 5] == 0.).float()).unsqueeze(1) * self.clf_head(clf_features)  # Gating with valid input
        # Pass through lambda (not predicted)
        out_lambda = x[:, 4].unsqueeze(1)
        
        return torch.cat([out_rt, out_uv, out_lambda, out_clf], dim=1)
    
    def predict(self, x, normalize_factor = None): 
        if normalize_factor is None:
            normalize_factor = 1.0
        
        self.eval()
        # x : [x, y, dx, dy, lambda, valid]

        if x.dim() == 1:
            x = x.unsqueeze(0)

        ###### Convert input to r, theta ######

        r_theta = transfo_pos_xy2r(x[:, 0], x[:, 1])
        d_rot = transform_ray_to_ref(x[:, 0], x[:, 1], x[:, 2:4])[:, :2]
        x_transformed = torch.cat([r_theta, d_rot, x[:, 4:]], dim=1)
        
        x_transformed[:, 4] /= 1000
        x_transformed[:, 0] /= normalize_factor

        print("Transformed input : ", x_transformed)

        #######################################
        pred = self.forward(x_transformed)

        # Add theta_in to theta_out
        new_pred = pred.clone()
        new_pred[:, 1:3] = compose_cos_sin(torch.cos(x_transformed[:, 1]), torch.sin(x_transformed[:, 1]), pred[:, 1], pred[:, 2])
        pred = new_pred
        theta = torch.atan2(pred[:, 2], pred[:, 1])

        updated_pred =  torch.cat([normalize_factor*pred[:, 0].unsqueeze(1), theta.unsqueeze(1), pred[:, 3:]], dim=1)

        # print("Updated pred : ", updated_pred)

        # Convert output to x, y
        out_xy = transfo_pos_r2xy(updated_pred[:, 0], updated_pred[:, 1])
        print("out_d : ", updated_pred[:, 2:4])
        out_dxy = transform_ray_to_cart_r(updated_pred[:, 0], updated_pred[:, 1], updated_pred[:, 2:4])
        final_pred = torch.cat([out_xy, out_dxy, updated_pred[:, 4:]], dim=1)

        final_pred[:, 4] *= 1000

        return final_pred
    
    def __call__(self, x, normalize_factor = None):
        return self.predict(x, normalize_factor=normalize_factor)
    


class RThetaModelNewDirXYWoSquare(nn.Module):
    def __init__(self, shared_sizes=[128, 64], rt_sizes=[64, 32], uv_sizes=[64, 32], clf_sizes=[32]):
        super().__init__()

        self.kwargs = {'shared_sizes': shared_sizes,
                       'rt_sizes': rt_sizes,
                       'uv_sizes': uv_sizes,
                       'clf_sizes': clf_sizes}
        # Shared base network
        shared_layers = []
        prev_size = 4  # Input features: x, y, dx, dy, lambda, valid
        for hidden_size in shared_sizes:
            shared_layers.extend([nn.Linear(prev_size, hidden_size), nn.ReLU()])
            prev_size = hidden_size
        self.shared_base = nn.Sequential(*shared_layers)
        shared_output_size = prev_size  # Output size of shared base

        # Branch for (x, y) regression
        rt_layers = []
        rt_prev_size = shared_output_size
        for hidden_size in rt_sizes:
            rt_layers.extend([nn.Linear(rt_prev_size, hidden_size), nn.ReLU()])
            rt_prev_size = hidden_size
        self.rt_branch = nn.Sequential(*rt_layers)
        self.rt_head = nn.Linear(rt_prev_size, 3)  # Predict r, cos(theta), sin(theta)

        # Branch for (dx, dy) regression
        uv_layers = []
        uv_prev_size = shared_output_size
        for hidden_size in uv_sizes:
            uv_layers.extend([nn.Linear(uv_prev_size, hidden_size), nn.ReLU()])
            uv_prev_size = hidden_size
        self.uv_branch = nn.Sequential(*uv_layers)
        self.uv_head = nn.Linear(uv_prev_size, 2)  # Predict u, v

        # Classification branch for validity
        clf_layers = []
        clf_prev_size = 4
        for hidden_size in clf_sizes:
            clf_layers.extend([nn.Linear(clf_prev_size, hidden_size), nn.ReLU()])
            clf_prev_size = hidden_size
        self.clf_branch = nn.Sequential(*clf_layers)
        self.clf_head = nn.Sequential(
            nn.Linear(clf_prev_size, 1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus(beta=0.5)

    def forward(self, x):
        shared_features = self.shared_base(x[:, [0, 2, 3, 4]])
        
        rt_features = self.rt_branch(shared_features)
        out_rt = self.rt_head(rt_features)
        #out_rt[:, 0] = self.relu(out_rt[:, 0])

        #print(out_rt[0, 0])
        # out0_rt = ((out_rt[:, 0])**2).unsqueeze(1)  # Ensure positive radius
        out0_rt = out_rt[:, 0].unsqueeze(1)  # r


        out1_rt = out_rt[:, 1:3]  # cos(theta), sin(theta)
        norm = torch.sqrt(out1_rt[:, 0]**2 + out1_rt[:, 1]**2) + 1e-8
        out1_rt = out1_rt / norm.unsqueeze(1)  # Normalize to unit circle

        out_rt = torch.cat([out0_rt, out1_rt], dim=1)
        
        uv_features = self.uv_branch(shared_features)
        out_uv = self.uv_head(uv_features)
        
        clf_features = self.clf_branch(x[:, [0, 2, 3, 4]])
        out_clf = (1-(x[:, 5] == 0.).float()).unsqueeze(1) * self.clf_head(clf_features)  # Gating with valid input
        # Pass through lambda (not predicted)
        out_lambda = x[:, 4].unsqueeze(1)
        
        return torch.cat([out_rt, out_uv, out_lambda, out_clf], dim=1)
    
    def predict(self, x, normalize_factor = None): 
        if normalize_factor is None:
            normalize_factor = 1.0
        
        self.eval()
        # x : [x, y, dx, dy, lambda, valid]

        if x.dim() == 1:
            x = x.unsqueeze(0)

        ###### Convert input to r, theta ######
        r_theta = transfo_pos_xy2r(x[:, 0], x[:, 1])
        # d_rot = x[:, 2:4]
        d_rot = transform_ray_to_cart_r(0, -r_theta[:, 1], x[:, 2:4])
        x_transformed = torch.cat([r_theta, d_rot, x[:, 4:]], dim=1)

        # print("R theta : ", r_theta)
        
        x_transformed[:, 4] /= 1000
        x_transformed[:, 0] /= normalize_factor

        # print("Transformed input : ", x_transformed)

        #######################################
        pred = self.forward(x_transformed)

        # Add theta_in to theta_out
        new_pred = pred.clone()

        theta_proj = r_theta[:, 1]
        new_dir = transform_ray_to_cart_r(0, theta_proj, pred[:, 3:5])
        new_pred[:, 1:3] = compose_cos_sin(torch.cos(theta_proj), torch.sin(theta_proj), pred[:, 1], pred[:, 2])
        pred = new_pred
        theta = torch.atan2(new_pred[:, 2], new_pred[:, 1])
        

        updated_pred =  torch.cat([normalize_factor*pred[:, 0].unsqueeze(1), theta.unsqueeze(1), new_dir[:, :2], pred[:, 5:]], dim=1)

        # print("R theta out : ", updated_pred[:, :2])

        # print("Updated pred : ", updated_pred)

        # Convert output to x, y
        out_xy = transfo_pos_r2xy(updated_pred[:, 0], updated_pred[:, 1])
        # print("out_d : ", updated_pred[:, 2:4])
        # out_dxy = transform_ray_to_cart_r(updated_pred[:, 0], updated_pred[:, 1], updated_pred[:, 2:4])
        out_dxy = new_dir[:, :2]
        final_pred = torch.cat([out_xy, out_dxy, updated_pred[:, 4:]], dim=1)

        # print("Final pred : ", final_pred)

        final_pred[:, 4] *= 1000

        return final_pred
    
    def __call__(self, x, normalize_factor = None):
        return self.predict(x, normalize_factor=normalize_factor)

    
if __name__ == "__main__":
    match_class("XYModel")

    # model = XYModel(shared_sizes = [128, 64], xy_sizes = [64, 32], dxdy_sizes = [64, 32], clf_sizes = [32])
    # normalize_factor = 4.

    # torch.save([model.kwargs, normalize_factor, model.state_dict()], '/home/lpaillet/Documents/Codes/DiffCassiSim/model_test.pt')

    # kwargs = {'shared_sizes': [256, 128], 'xy_sizes' : [64, 64], 'dxdy_sizes' : [64,64,32,16], 'clf_sizes':[128, 64, 32]}

    # model = XYModel(**kwargs)
    # model.load_state_dict(torch.load('/home/lpaillet/Documents/Codes/DiffCassiSim/separate10_MAP051925-A-Zemax(ZMX)_forward.pt', map_location='cpu'))
    # model.eval()
    # input = torch.tensor([[0.1, 0.2, 0.01, -0.02, 550., 1.0]])
    # output = model(input)


    # model.load_state_dict(torch.load('/home/lpaillet/Documents/Codes/DiffCassiSim/separate10_MAP051925-A-Zemax(ZMX)_backward.pt', map_location = 'cpu'))
    # output2 = model(input)
    # print("Output forward:", output)
    # print("Output backward:", output2)

    # model.load_state_dict(torch.load('/home/lpaillet/Documents/Codes/DiffCassiSim/separate10_forward.pt', map_location='cpu')[2])
    # output3 = model(input)

    # model.load_state_dict(torch.load('/home/lpaillet/Documents/Codes/DiffCassiSim/separate10_backward.pt', map_location = 'cpu')[2])
    # output4 = model(input)
    # print("Output forward 2:", output3)
    # print("Output backward 2:", output4)

    match_class("RThetaModel")

    kwargs, normalize_factor, state_dict = torch.load('/home/lpaillet/Documents/Codes/DiffCassiSim/proxy_raytracing/good_model/fullload_sincos_radial_same_ref5_MAP051925-A-Zemax(ZMX)_backward.pt', map_location = 'cpu')
    model = RThetaModel(**kwargs)
    model.load_state_dict(state_dict)

    input = torch.tensor([[0.1, 0.2, 0.01, -0.02, 550., 1.0]])
    output = model(input) 

    print(output)
